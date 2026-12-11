# Coverage reconciliation: supported data, not just matching headings

## 1. Summary

Three missing routines: `gateway-release-handed-off-receipts` and `gateway-displace-superseded-bot-title` (gateway.md); `admissions-compact-api-payload` (state-backfills.md). All three still have a boot caller at `v1.0.2:gateway/session_authority.py:1887–1890` or `v1.0.2:gateway/session_api_turn.py:333–334`. They change durable, already-settled data; none is permission to complete a live delivery. See §5 for the distinguishing fixtures.

Counts are by source heading in §2, by rung in §3, and by source bullet in §4; do not sum them as unique routines. `python3 upgrade-tool/docs/catalogue/check_catalogue.py --uncited` returns 48 headings, **202 entries, 201 distinct IDs**, zero malformed tables, exit 1 for the duplicate pairing ID (checker lines 79–104). “Uncited” means a syntactic miss, not necessarily absent even from a catalogue crosswalk: e.g. credentials.md:383–385 separates filename and line into different table cells. Do not schedule a routine again to fix a citation.

|Sweep|Results|
|---|---|
|48 uncited headings|23 covered as written; 1 covered body with incorrect variant scope; 13 entirely not conversions; 9 mixed covered/not conversions; 2 headings contain the 3 MISSING routines.|
|Six queried rungs (26–29, 31–32)|6 covered; 0 missing. Rung 30 is shown for context, not counted again.|
|165 final-release bullets|142 covered at a nonempty target cell; 12 below-floor-only; 8 client-owned notices; 3 other nonconversions; 0 missing among those bullets. **The final spec omits the three missing routines**, so the reverse sweep alone cannot establish complete coverage.|

## 2. Uncited spec entries

Paths in the first column are relative to `docs/research/`. Within each row **T** means the tag for the right side of the filename (`src/hermes_upgrade/__init__.py:8–33`), **Z** means `v1.0.2`. An evidence span beginning with a path is at T unless noted. The groups below expand to *separate* actions, not proposed umbrella steps. Identifiers are unique across catalogues except for pairing. The owning catalogue is given by the group or by the prefix in the legend. To reproduce a cell check: `python3 upgrade-tool/docs/catalogue/check_catalogue.py --plan TARGET`; the value after `@` is the first release of the variant, not the introduction date.

* **OPEN**: state-schema `state-declared-schema` (tables, columns, post-ALTER indexes/triggers), gateway `state-gateway-declarations` (gateway subset), `routing-heal-primary-key`; state-schema `state-usage-primary-key`, `state-fresh-version`; state-backfills `messages-null-active`, `messages-uid-backfill` (run past one slice); state-schema `state-rung-30` using state-fts `fts-filter-trigram-sessions`, then `state-version-advance`; state-backfills `sessions-duplicate-titles` before state-schema `state-title-unique`, then `state-file-generation`. Journal selection when requested is `state-journal-mode`. Historical gates below schema 25 are not reached on supported input (see §4). Evidence: `v0.22.2:hermes_state_schema.py:922–1216`, `v0.22.3:hermes_state_schema.py:940–1247`; `git diff v0.22.3 v0.22.6 -- hermes_state_schema.py`.
* **SEARCH**: state-fts `fts-align-word-source` (recognized source/view); `fts-reconcile-search-schema` (tables, projections, sync and bootstrap population); `fts-narrow-update-triggers`; `fts-stamp-layout` (only settled layout). Separate damaged/orphan shadow detachment and admitted stale-index recovery: **recovery**, state-fts §6 row 211; no opt-in inline→external promotion. Do not equate this with `fts-finish-rebuild`, which drains an already claimed high-water frontier. Evidence: `v0.22.2:hermes_state_schema.py:564–689,1217–1306`, `v0.22.3:hermes_state_schema.py:580–705,1026–1048,1248–1338`.
* **VIEWS**: gateway `telegram-topics-v3` (only used tables, default profile and valid bindings); state-backfills `sessions-acp-cwd` (stored ACP model_config, not checkout inference) and `messages-display-slots` (writable history, identity + order). Evidence: `v0.22.3:hermes_state_telegram.py:92–162`, `v0.22.5:hermes_state_sessions.py:905–925`, `v0.22.5:hermes_state_messages.py:1171–1228`.
* **AUX**: kanban `projects-declared-schema`; other-stores `runs-idempotency-schema`, `verification-schema`, `discord-recovery-schema`; cron `notepad-declared-schema`. **MET**: other-stores `metrics-counter-resource-key` (v1 aggregates, three literal unknown dimensions) and `metrics-schema` (outbox, consent tables and stamp). **EXEC**: cron `executions-declared-schema` (including incident DDL only at its own opener), `executions-handoff-columns`, `executions-delivery-outcome`, `executions-occurrence-column`, `executions-progress-column`. **QUEUE**: cron `deliveries-widen-status`, `delivery-tombstones-widen-status`, `deliveries-declared-schema`. No synthetic incident, receipt or send. See `v0.22.3:hermes_cli/projects_db.py:114–133`, `v0.22.3:gateway/platforms/api_server_run_idempotency.py:65–119`, `v0.22.3:agent/verification_evidence.py:119–154`, `v0.22.3:plugins/platforms/discord/recovery.py:55–82`, `v0.22.3:cron/notepad.py:32–61`, `v0.22.5:hermes_cli/observability/shared_metrics.py:503–537`, `v0.22.5:cron/executions.py:56–100`, `v0.22.5:cron/incidents.py:60–103`, `v0.22.5:cron/delivery_queue.py:89–151`.
* For brevity **S** = `hermes_state_schema.py`, **P** = `gateway/session_persistence.py`, **G** = `hermes_cli/auth_oauth_grants.py`, **A** = `hermes_cli/auth.py`, **I** = `hermes_cli/install_identity.py`, **U** = `hermes_cli/update_cmd_maint.py`. Other unqualified IDs beginning `routing-/telegram-/rooms-/local-/delivery-add-` are gateway; `sessions-/messages-` state-backfills; `state-` state-schema unless explicitly noted; `pool-/auth-/oauth-` credentials; `config-` config. **C** = covered; **N** = not a tool conversion (class and disposition given); **M** = MISSING. Multiple letters retain distinct verdicts for composite headings.

|Spec entry|Action(s)|Verdict|Catalogue: routine or §6 disposition|Evidence at T (and final reader where applicable)|
|---|---|---|---|---|
|0.20.1__0.20.2.files.md:L42|Import v1 external Desktop connections, including attributable credential envelopes; retain old file|N|Needs client/keychain; home-layout §6:350, credentials §6:357, notice. Real client conversion, not a home step.|v2026.8.16:apps/desktop/electron/connection-registry.ts:610ff; Z:apps/desktop/electron/gateway-connections-store.ts:672ff,790–825 (still imports v1)|
|0.21.1__0.21.2.md:L76|Adopt differing shared identity into eligible profile; publish an existing shareable profile identity if shared empty; mint only in absence|N|Derived/runtime identity authority; credentials §6:352; external mint §6:358 notice. Not an old→new credential schema. Do not broadcast a guest or copy a renewal across accounts.|hermes_cli/anon_auth.py:250–255,290–359; Z:hermes_cli/anon_auth.py:632–700 (account-protection guard; explicit creator)|
|0.21.4__0.21.5.md:L26|Affirmative `disabled` → `enabled:false`; publish successful stamp|C|config-rung-46; config-stamp-advance|hermes_cli/config_migrations.py:608–632; `git diff v2026.9.21 v2026.9.24 -- hermes_cli/config_migrations.py`|
|0.22.0__0.22.2.md:L26|Test corrupted live store; select first valid home snapshot; replace/recheck|N|Recovery, state-schema §5 addition below (for catalogue §6); notice if only older backup survives|U:418–495; Z:U:620–657|
|0.22.0__0.22.2.md:L72|Writable schema/PK/stamp, UID, title conflict, generation; search layout and stale recovery|C/N|OPEN; SEARCH (recovery only for damage)|S:708–832,922–1306; hermes_state.py:1164–1205|
|0.22.0__0.22.2.md:L91|Topic rebuild; ACP cwd; display slots; Desktop-attributable owner|C|VIEWS; sessions-owner-profile (Desktop variant, not later authority boot)|hermes_state_telegram.py:27–162; hermes_state_sessions.py:940–976; hermes_state_messages.py:1202–1275; apps/desktop/src/lib/legacy-session-owner-backfill.ts:47–92|
|0.22.1__0.22.3.files.md:L78|Keep syntactically corrupt auth bytes as sidecar; no empty-store write|N|Recovery, credentials §6:350 leave|A:739–784; Z:A:720–751|
|0.22.1__0.22.3.files.md:L85|Heal copied pool rows/provider blocks/Anthropic singleton; then normal selected-provider load and owned save|C|oauth-consolidate-forks; auth-normalize-envelope, auth-normalize-nous-url on save; pool-strip-borrowed-secrets, pool-normalize-auth-type, pool-reconcile-seeds, pool-seed-custom, pool-prune-borrowed-grants, pool-normalize-priorities as applicable. Never rotate.|G:379–483,484–544,556–814; agent/credential_pool.py:3023–3056|
|0.22.1__0.22.3.files.md:L100|Validate existing/mint root install identity on demand|N|Derived/runtime; home-layout §6:356 leave|I:50–85; Z:I:55–85|
|0.22.1__0.22.3.stores.md:L27|Verify/select snapshot, preserve higher destination epoch, restore|N|Recovery; state-schema §5 addition; notice|U (compare `git diff v0.22.1 v0.22.3 -- hermes_cli/update_cmd_maint.py hermes_cli/backup_restore.py`); hermes_cli/backup_restore.py:160–238; Z:U:620–657|
|0.22.1__0.22.3.stores.md:L55|Recognized view and trigger repairs, coupled rebuild, settlement stamp; stale recovery|C/N|SEARCH; do not clear shared high-water before coupled rebuild|S:454–501,580–705,1026–1048,1248–1337|
|0.22.1__0.22.3.stores.md:L64|Fence stale child executions; retire/mark unknown; interrupt steering; resolve unattended unknown admissions only|N|In-flight reconciliation, state-schema §6:257, gateway §6:476 leave; old nonterminal status is not a format|gateway/session_authority.py:1370–1389; hermes_state_runtime.py:447–458; hermes_state_runtime_workers.py:48–104; Z:persistence/sqlite/workers/_runtime_workers.py:88–104|
|0.22.1__0.22.3.stores.md:L101|Room/event tables, authority/bytes/tombstones/remote key; import sibling; policy DDL; driver CHECK; per-room reset and replay|C|rooms-reconcile-authority; rooms-import-pre-isolation; rooms-policy-schema; rooms-driver-schema; rooms-policy-replay|gateway/hosted_rooms.py:310–401,431–464; gateway/hosted_rooms_legacy_import.py:21–143; gateway/hosted_room_driver.py:226–311; gateway/hosted_room_policy_checkpoint.py:23–85,252–316|
|0.22.1__0.22.3.stores.md:L118|Five distinct auxiliary opens; delivery column; legacy topic tables|C|AUX; delivery-add-adapter-profile; telegram-topics-v3|See AUX; gateway/delivery_ledger.py:171–208; hermes_state_telegram.py:25–162|
|0.22.2__0.22.1.files.md:L65|Back up corrupt bytes; separately normalize legacy envelope and Nous URL on actual save|N/C|Recovery, credentials §6:350 leave; auth-normalize-envelope, auth-normalize-nous-url|A:735–808; hermes_cli/auth_nous.py:96ff; Z:A:720–763|
|0.22.2__0.22.1.files.md:L72|Consolidate matching copied grant rows, blocks, and PKCE singleton, preserve independent credentials|C|oauth-consolidate-forks|G:417–544,577–708,725–814|
|0.22.2__0.22.1.files.md:L103|Import missing unfenced rows; resolve ended peers, including pruning/repointing; normalize tri-state YOLO on save|C|routing-import-mirror; routing-heal-ended-peer; routing-normalize-entry. Disabled mirror strip not yet carried.|P:247–330,331–415,451–503; gateway/session.py:540–637|
|0.22.2__0.22.1.stores.md:L40|Begin authority epoch and fence interrupted inputs; backfill missing profile on established owner|N/C|In-flight reconciliation state-schema §6:257; sessions-owner-profile|gateway/session_authority.py:1034–1072; Z:gateway/session_authority.py:1885|
|0.22.2__0.22.1.stores.md:L47|Old topic key, ACP cwd, display slots, first ledger open/column|C|VIEWS; delivery-add-adapter-profile|hermes_state_telegram.py:26–162; hermes_state_sessions.py:890–907; hermes_state_messages.py:1241–1292; gateway/delivery_ledger.py:171–208|
|0.22.2__0.22.1.stores.md:L63|Recover abandoned children and replay/drop old undelivered completion separately|N|In-flight reconciliation / retention; state-backfills §5 addition for §6|tools/async_delegation.py:247–350; Z:agent/subagents/background.py:219–348|
|0.22.2__0.22.1.stores.md:L109|Projects, reservations, verification, notepad, Discord; rekey metric counters and install outbox/consent schema|C|AUX; MET|See AUX/MET; hermes_cli/observability/shared_metrics.py:503–538|
|0.22.3__0.22.4.md:L40|Check damaged DB, guarded snapshot restore with epoch floor|N|Recovery; state-schema §5 addition; notice|U:416–488; hermes_cli/backup_restore.py:160–274; Z:U:620–657|
|0.22.3__0.22.4.md:L77|Read/validate or mint root install ID|N|Derived/runtime; home-layout §6:356 leave|I:50–87; Z:I:55–85|
|0.22.3__0.22.4.md:L84|Ordinary schema, PKs, active/UID, version, title, generation; defer search to L99|C|OPEN|S:724–994,1050–1246; hermes_state.py (locate `git grep -n _ensure_db_file_generation v0.22.4`)|
|0.22.3__0.22.4.md:L99|Repair recognized index layouts and sync triggers, stamp; damaged index recovery|C/N|SEARCH|S:213–305,340–469,580–705,1026–1048,1248–1338|
|0.22.3__0.22.4.md:L128|Rebuild pre-profile topic keys; filter orphan bindings; indexes and stamp|C|telegram-topics-v3|hermes_state_telegram.py:28–64,92–162|
|0.22.3__0.22.4.md:L167|Five auxiliary stores; delivery obligations; executions and incidents; delivery CHECKs; metrics; additive raw delegation open|C|AUX; delivery-add-adapter-profile; EXEC; QUEUE; MET; state-declared-schema|See group evidence; `git diff v0.22.3 v0.22.4 -- cron gateway/delivery_ledger.py hermes_cli/projects_db.py tools/async_delegation.py`|
|0.22.3__0.22.4.md:L194|Use real terminal delivery receipt to settle execution and latest matching job, no synthetic send|N|In-flight reconciliation; cron §6:378,384 leave/notice for external owner|cron/delivery_outcome.py:20–94; cron/executions.py:343–415; Z:cron/delivery_outcome.py:260–284|
|0.22.4__0.22.5.md:L39|Bounded check; first valid snapshot; preserve destination epoch|N|Recovery; state-schema §5 addition; notice|U:416–490; hermes_cli/backup_restore.py:160–241; Z:U:620–657|
|0.22.4__0.22.5.md:L78|WAL fallback; ordinary DB settlement, uniqueness, UID; search geometry/trigger/stamp and recovery|C/N|OPEN; SEARCH|S:940–1247,1248–1338; hermes_state.py:1178–1220|
|0.22.4__0.22.5.md:L90|Stamp known owner; propagate established creation surface up qualifying compression edges|C|sessions-owner-profile; sessions-compression-source|gateway/session_authority.py:1337–1394; hermes_state_compression.py:107–178,225–239|
|0.22.4__0.22.5.md:L104|ACP cwd; display order/identity; profile-qualified Telegram tables|C|VIEWS|hermes_state_sessions.py:905–925; hermes_state_messages.py:1171–1228; hermes_state_telegram.py:92–162|
|0.22.4__0.22.5.md:L118|Establish on-demand installation identity|N|Derived/runtime; home-layout §6:356 leave|I:16–23,50–87; Z:I:55–85|
|0.22.4__0.22.5.md:L140|Auxiliary and metrics stores; execution/incident and delivery ledgers; launch-home obligations|C|AUX; MET; EXEC; QUEUE; delivery-add-adapter-profile|See group evidence; gateway/delivery_ledger.py:171–208|
|0.22.5__0.22.6.files.md:L61|Preserve corrupt store; normalize legacy auth envelope/URL on save; reunite same-lineage grants by issuance, both root representations|N/C|Credentials §6:350 recovery; auth-normalize-envelope; auth-normalize-nous-url; oauth-consolidate-forks|A:722–771; G:396–512,536–573,606–736; `git diff v0.22.5 v0.22.6 -- hermes_cli/auth_oauth_grants.py`|
|0.22.5__0.22.6.files.md:L77|Import mirror, repair provable missing origin, normalize on save, prune/repoint ended peers, remove fenced keys even on disabled mirror|C|routing-import-mirror; routing-restore-origin; routing-normalize-entry; routing-heal-ended-peer; routing-strip-retired-mirror|P:316–443,443–533,584–628|
|0.22.5__0.22.6.stores.md:L26|Interleaved canonical open, UID, version, title, generation and search; damage-only recovery|C/N|OPEN; SEARCH|S:724–936,940–1338; hermes_state.py:1180–1220|
|0.22.5__0.22.6.stores.md:L36|Owner, compression surface, ACP, display, topics, delivery column, raw additive delegation open|C|sessions-owner-profile; sessions-compression-source; VIEWS; delivery-add-adapter-profile; state-declared-schema|gateway/session_authority.py:1465–1521; hermes_state_compression.py:136–178; tools/async_delegation.py:142–158; gateway/delivery_ledger.py:171–208|
|0.22.5__0.22.6.stores.md:L51|Release **already handed-off** receipts and move prior segments; separately displace canonical Bot Chat title only after its lane has moved again|M|gateway: gateway-release-handed-off-receipts; gateway-displace-superseded-bot-title. Not compression receipt adoption or duplicate title repair.|gateway/session_authority.py:1522–1525; hermes_state_local.py:172–267; gateway/session_bot.py:248–273,322–335|
|0.22.5__0.22.6.stores.md:L58|Advance verified receipt and routing tips; increment revision once, with changed boot reach|C*|local-adopt-untracked-compression; SQL covered, selector/variant correction §6|gateway/session_local_recovery.py:93–123,402–411,448–453; hermes_state_local_lineage.py:102–164|
|0.22.5__0.22.6.stores.md:L95|Widen existing execution CHECK, complete columns, indexes/independent incident opener|C|cron: executions-widen-status; EXEC|cron/executions.py:62–133; cron/incidents.py:60–103|
|0.22.5__0.22.6.stores.md:L102|Widen two queue CHECKs, additive queue DDL; separately fence dead executions and abandoned deliveries|C/N|QUEUE; in-flight reconciliation, cron §6:378–379 leave; actual external delivery §6:384 notice|cron/delivery_queue.py:89–151; cron/executions.py:161–219,468–558; Z:cron/delivery_queue.py:284–337|
|0.22.5__0.22.6.stores.md:L109|Replace redundant inline image bytes with verified retained digest; null terminal non-Responses history in same write|M|state-backfills: admissions-compact-api-payload. No age cutoff, deletion, worker transition or network access.|gateway/session_api_media.py:81–147; gateway/session_api_turn.py:280–311|
|0.22.5__0.22.6.stores.md:L124|Five auxiliary opens and two telemetry conversions|C|AUX; MET|hermes_cli/observability/shared_metrics.py:510–564; see AUX|
|0.23.0__0.23.1.stores.md:L53|Managed display revision trigger, no transcript backfill|C|state-declared-schema|hermes_state_common.py:803–811; hermes_state_schema.py:933–949|
|0.23.0__0.23.1.stores.md:L61|Restore missing delegate parent except compressed-subagent continuation, then stamp|C|state-rung-33; state-version-advance|S:1075–1093,1124–1125|
|0.23.1__0.23.2.stores.md:L42|Create empty resumable-subagent ledger; no import from async_delegations|C|state-declared-schema|hermes_state_common.py:760–771; S:961–974|
|0.23.2__0.23.3.files.md:L21|Raw-text evidence for installer-owned TTL removal; normal save/canonicalization and published version|C|config-rung-54; config-turns-canonicalize; config-model-canonicalize; config-stamp-advance|hermes_cli/config_migrations.py:760–813; hermes_cli/config.py:1499–1575,1825–1871|

**Historical membership cross-check.** Cells below are variant first releases read from the owning §5 rows (not copied from a spec's “unchanged” label). Only targets used in the §2 mapping are shown; a dash here means *not used for that heading*, not “absent from the migration”. Short names in this table omit the common `0.` prefix. Grouped IDs have identical results for the applications indicated. This also distinguishes a covered SQL body with a wrong caller boundary (asterisk) from a genuinely missing routine.

|Routine(s)|Targets → variant first release|
|---|---|
|config-rung-46; config-stamp-advance|21.5 → 21.5; stamp also at 23.3 → 23.3|
|state-rung-30; fts-filter-trigram-sessions|22.2,22.4–22.6 → 21.2|
|messages-null-active; state-file-generation; state-journal-mode|22.2,22.4–22.6 → 20.0, 21.1, 21.3 respectively|
|sessions-duplicate-titles; state-title-unique|22.2,22.4–22.6 → 21.6|
|messages-uid-backfill; state-fresh-version; state-version-advance|22.2 → 21.6; 22.4–22.6 → 22.3; version advance additionally at 23.1 → 23.1|
|fts-align-word-source; fts-stamp-layout|22.2 → 21.4; 22.3–22.6 → 22.3|
|fts-narrow-update-triggers; fts-reconcile-search-schema|22.2,22.3–22.6 → 21.4|
|routing-heal-primary-key; state-usage-primary-key|22.2,22.4–22.6 → 21.4|
|state-gateway-declarations|22.2 → 21.1; 22.4–22.6 → 22.3|
|state-declared-schema|22.2 → 21.6; 22.4–22.6 → 22.3; 23.1 → 23.1; 23.2 → 23.2|
|sessions-owner-profile|22.2 → 20.6; 22.1,22.5,22.6 → 22.1|
|sessions-acp-cwd; telegram-topics-v3|All cited VIEWS targets → 21.4|
|messages-display-slots|22.2,22.1 → 21.6; 22.5,22.6 → 22.3|
|auth-normalize-envelope; auth-normalize-nous-url|22.1,22.3,22.6 → 20.1 and 20.0 respectively|
|oauth-consolidate-forks|22.1,22.3 → 21.6; 22.6 → 22.6|
|pool-normalize-auth-type; pool-normalize-priorities; pool-strip-borrowed-secrets|22.3 → 20.0|
|pool-prune-borrowed-grants; pool-reconcile-seeds; pool-seed-custom|22.3 → 21.6, 22.3, 22.3 respectively|
|rooms-import-pre-isolation; rooms-driver-schema|22.3 → 21.4 and 21.0 respectively|
|rooms-policy-replay; rooms-policy-schema; rooms-reconcile-authority|22.3 → 22.1|
|projects-declared-schema; discord-recovery-schema; verification-schema; notepad-declared-schema; runs-idempotency-schema|All cited AUX targets → 20.0, 20.0, 21.2, 20.1, 21.0 respectively|
|delivery-add-adapter-profile|22.1,22.3–22.6 → 20.6|
|routing-normalize-entry; routing-heal-ended-peer; routing-import-mirror|22.1 → 22.1 for all; 22.6 → 22.1, 22.3, 22.3 respectively|
|metrics-counter-resource-key; metrics-schema|All cited MET targets → 20.1 and 21.1 respectively|
|executions-handoff-columns; executions-occurrence-column; executions-delivery-outcome; executions-progress-column|All cited EXEC targets → 21.1, 21.1, 21.2, 21.6 respectively|
|executions-declared-schema; executions-widen-status|22.4,22.5 → 21.6 (declaration only); 22.6 → 22.6 (both)|
|deliveries-declared-schema; deliveries-widen-status; delivery-tombstones-widen-status|22.4–22.6 → 21.4|
|sessions-compression-source|22.5,22.6 → 22.3|
|routing-restore-origin; routing-strip-retired-mirror; local-adopt-untracked-compression*|22.6 → 22.6, 22.3, 22.3* respectively|
|state-rung-33|23.1 → 23.1|
|config-rung-54; config-turns-canonicalize; config-model-canonicalize|23.3 → 23.3, 21.5, 21.4 respectively|

## 3. Ladder rungs 26 to 32

Reproduction: `git log --oneline -G '^SCHEMA_VERSION = (26|27|28|29|30|31|32)$' v2026.8.3..v0.22.3 -- hermes_state_common.py`; `git grep -n 'current_version <' TAG -- 'hermes_state*.py' persistence/sqlite/_schema.py`. Inspect both the constant-changing commit and the released opener: a transient v29 branch on main is not a separate executable rung at a target tag. The 0.22.2 branch predates 0.22.1 in data order.

|Rung|What shipped, including independent effects|Coverage|
|---|---|---|
|26|No `<26` block. `git show e89532d97eb -- hermes_state_common.py`: metadata generation column; other release DDL is not gated on 26. Existing-version path jumps to constant if FTS permits (`v2026.8.16:hermes_state_schema.py:1153–1163`).|state-declared-schema (0.20.2); state-version-advance (0.20.2).|
|27|No `<27`. `git show 238b6c1ab98 -- hermes_state_common.py`: nullable `sessions.compression_recovery_deadline REAL`, not a backfill of a time from the upgrade clock.|state-declared-schema and state-version-advance, both 0.21.1 at first target.|
|28|No `<28`. `git show 8e4366d358b -- hermes_state_common.py`: nullable `sessions.tool_names TEXT`, not a retrospective tool inventory.|Same two routines, 0.21.1.|
|29|Not stamp-only: `git show ea65fcd980a -- hermes_state_schema.py` introduced the cron exclusion. Released `<30` rebuild also excludes delegate children. Word FTS unaffected; do not rebuild twice. `v2026.9.7:hermes_state_schema.py:920–924,957–961`.|state-rung-30 + fts-filter-trigram-sessions (both 0.21.1); state-version-advance.|
|30 (context)|One call to `_migrate_trigram_cron_exclusion`; guarded by saved version and FTS5, its result controls stamp eligibility. `v1.0.2:persistence/sqlite/_schema.py:1318–1323,1347–1348`.|Same combined body as 29; no second routine.|
|31|No `<31`. UID columns/insert trigger independent of bounded UID fill; fresh branch writes its done flag. At 0.21.6 `git show 751d8526e35 -- hermes_state_common.py hermes_state_schema.py`; `v0.21.6:hermes_state_schema.py:989–998,1059–1067,1110–1111`. Different branch added runtime ledger objects under the **same** number (`git show 0695b12b4c4 -- hermes_state_common.py`; `v0.22.1:hermes_state_common.py:372–682`).|state-declared-schema (0.21.6 then 0.22.1), messages-uid-backfill, state-fresh-version, state-version-advance.|
|32|Explicit “no data migration”: `v0.22.3:hermes_state_common.py:284–289`; `v0.22.3:hermes_state_schema.py:1130–1137`. Records prior declarative additions; do not fabricate runtime epoch, admission or worker rows. Release also adds transcript revision DDL independently.|state-version-advance, state-declared-schema (0.22.3); fresh row via state-fresh-version.|

## 4. Reverse sweep of 1.0.2

Each L-number refers to `research/1.0.1__1.0.2.md`, including the exact `v1.0.2:path:line` call site printed on that bullet. Sources were checked with `git show v1.0.2:<path>` at those offsets. Only **yes** means a nonempty 1.0.2 cell. **Floor** is deliberately not mislabeled “not a conversion”: the code is real but no supported input can enter it. State floor 25 (`v2026.8.3:hermes_state_common.py:155`); config floor 33, plus the *specific* unstamped allowlist (`v1.0.2:hermes_cli/config_migrations.py:1093–1149`). A function in a dispatch table alone does not justify a nonempty cell. **Client** denotes notice for external/client-owned state, not a claim that the client makes no persistent conversion.

|Spec line|Catalogue routine(s) or disposition|Covered?|
|---|---|---|
|L111|dotenv-seed-profile|yes|
|L112|soul-replace-stock|yes|
|L113|config-first-stamp|yes|
|L114|dotenv-normalize-lines|yes|
|L118|config-rung-12|yes|
|L119|config-rung-13; no unstamped dispatch|floor|
|L120|config-rung-14|yes|
|L121|config-rung-16|yes|
|L122|config-rung-17|yes|
|L123|config-rung-21|floor|
|L124|config-rung-23|floor|
|L125|config-rung-25|floor|
|L126|config-rung-29|yes|
|L127|config-rung-31|floor|
|L128|config-rung-32|floor|
|L129|config-rung-33|yes|
|L130|config-rung-34|yes|
|L131|config-rung-35|yes|
|L132|config-rung-36|yes|
|L133|config-rung-37|yes|
|L134|config-rung-38|yes|
|L135|config-rung-39|yes|
|L136|config-rung-40|yes|
|L137|config-rung-41; soul-remove-bot-protocol|yes|
|L138|config-rung-42|yes|
|L139|config-rung-43|yes|
|L140|config-rung-44|yes|
|L141|config-rung-45|yes|
|L142|config-rung-46|yes|
|L143|config-rung-47|yes|
|L144|config-rung-48|yes|
|L145|config-rung-49|yes|
|L146|config-rung-50|yes|
|L147|config-rung-51|yes|
|L148|config-rung-52; left-core-record-split-use|yes|
|L149|config-rung-53|yes|
|L150|config-rung-54|yes|
|L151|config-rung-55; left-core-record-split-use|yes|
|L152|config-rung-56|yes|
|L153|config-rung-57|yes|
|L154|config-mcp-disable-suspicious|yes|
|L155|config-stamp-advance|yes|
|L156|relay-convert-exporters; home-layout §6:348 notice if validator unavailable|yes|
|L160|state-declared-schema; state-gateway-declarations|yes|
|L161|fts-retire-cjk|yes|
|L162|state-declared-schema; state-gateway-declarations|yes|
|L163|routing-heal-primary-key|yes|
|L164|state-usage-primary-key|yes|
|L165|sessions-reset-delegate-heal|yes|
|L166|state-declared-schema|yes|
|L167|state-declared-schema|yes|
|L168|state-declared-schema|yes|
|L169|state-declared-schema|yes|
|L170|messages-null-active|yes|
|L171|state-fresh-version|yes|
|L172|State v16, historical delegate tag; state-schema §2:11|floor|
|L173|State v18, historical metadata import; not current routing-mirror import|floor|
|L174|State v20, aggregate seed; not usage primary-key repair|floor|
|L175|State v22 gated copy; independently covered shape heal state-usage-primary-key at L164|floor|
|L176|State v23 offer; not automatic FTS optimization|floor|
|L177|State v25 prompt interning, gate strictly less than 25|floor|
|L178|state-rung-33|yes|
|L179|state-rung-34|yes|
|L180|state-rung-35|yes|
|L181|messages-uid-backfill|yes|
|L182|state-rung-30; fts-filter-trigram-sessions (one body)|yes|
|L183|state-version-advance|yes|
|L184|sessions-duplicate-titles; state-title-unique|yes|
|L185|fts-align-word-source|yes|
|L186|fts-reconcile-search-schema|yes|
|L187|fts-narrow-update-triggers|yes|
|L188|fts-stamp-layout|yes|
|L189|messages-refusal-tail|yes|
|L190|state-file-generation|yes|
|L194|rooms-reconcile-authority|yes|
|L195|rooms-reconcile-authority|yes|
|L196|rooms-reconcile-authority|yes|
|L197|rooms-reconcile-authority|yes|
|L198|rooms-reconcile-authority|yes|
|L199|rooms-import-pre-isolation|yes|
|L200|rooms-driver-schema|yes|
|L201|rooms-driver-schema|yes|
|L202|rooms-replica-schema|yes|
|L203|rooms-policy-schema|yes|
|L204|rooms-policy-replay|yes|
|L205|rooms-policy-replay|yes|
|L206|rooms-attachment-schema|yes|
|L207|rooms-work-source-schema; rooms-work-authority-v3|yes|
|L211|kanban-declared-schema|yes|
|L212|kanban-declared-schema|yes|
|L213|kanban-copy-failure-count; kanban-copy-failure-error|yes|
|L214|kanban-declared-schema; kanban-scheduled-deadlines|yes|
|L215|kanban-declared-schema|yes|
|L216|kanban-declared-schema|yes|
|L217|kanban-declared-schema; kanban-notify-delivery-mode|yes|
|L218|kanban-declared-schema|yes|
|L219|kanban-synthesize-running-run|yes|
|L220|kanban-event-kind-rename|yes|
|L221|kanban-rebuild-drifted-ids|yes|
|L222|kanban-non-heartbeat-index|yes|
|L223|kanban-notify-identity-fill|yes|
|L224|projects-declared-schema|yes|
|L225|executions-declared-schema|yes|
|L226|executions-widen-status|yes|
|L227|EXEC (four column routines and declared indexes)|yes|
|L228|executions-declared-schema (its independent incident initializer)|yes|
|L229|deliveries-widen-status; delivery-tombstones-widen-status|yes|
|L230|deliveries-declared-schema|yes|
|L231|notepad-declared-schema|yes|
|L232|response-schema|yes|
|L233|response-replay-settlement|yes|
|L234|response-admission-settlement|yes|
|L235|runs-idempotency-schema|yes|
|L236|verification-schema|yes|
|L237|metrics-counter-resource-key|yes|
|L238|metrics-schema|yes|
|L239|metrics-schema|yes|
|L240|discord-recovery-schema|yes|
|L244|gateway-seed-container-intent|yes|
|L245|gateway-persist-run-intent|yes|
|L246|sessions-owner-profile|yes|
|L247|sessions-compression-source|yes|
|L248|routing-import-mirror|yes|
|L249|routing-restore-origin|yes|
|L250|routing-strip-retired-mirror|yes|
|L251|rooms-handoff-standalone|yes|
|L252|rooms-handoff-standalone (retry, not another migration)|yes|
|L253|pairing-merge-directories; credentials and gateway both have a cell; select one owner (§6)|yes|
|L254|delivery-add-adapter-profile|yes|
|L255|telegram-topics-v3|yes|
|L256|routing-adopt-slack-peer|yes|
|L257|local-adopt-legacy-session|yes|
|L258|rooms-adopt-legacy-authority|yes|
|L262|config-turns-canonicalize; config-model-canonicalize|yes|
|L263|config-first-stamp; left-core-record-split-use|yes|
|L264|config-backups-relocate; config-backups-permissions|yes|
|L265|auth-normalize-envelope; auth-normalize-nous-url|yes|
|L266|oauth-consolidate-forks|yes|
|L267|pool-strip-borrowed-secrets|yes|
|L268|pool-normalize-priorities; pool-normalize-auth-type|yes|
|L269|auth-normalize-suppression|yes|
|L270|pool-merge-custom-key|yes|
|L271|plugins-nest-catalog-record|yes|
|L272|checkpoints-archive-legacy|yes|
|L273|checkpoints-refresh-excludes|yes|
|L274|messages-display-slots|yes|
|L275|sessions-acp-cwd|yes|
|L276|sessions-project-root (same call also catalogued as projects-session-repo-root; §6)|yes|
|L277|jobs-container; jobs-repeat-completed|yes|
|L278|jobs-legacy-id; jobs-schedule-object; jobs-invalid-run-times|yes|
|L279|jobs-offset-reanchor|yes|
|L280|jobs-scrub-retained-errors|yes|
|L281|Derived read view, not general writeback; home-layout §6:342 leave|not a conversion|
|L282|Client profile selector; home-layout §6:350 notice|client|
|L283|Client connection registry; home-layout §6:350, credentials §6:357 notice|client|
|L284|Client token import; credentials §6:357 notice|client|
|L285|Client first-contact seed from actual client values, not a transformation using only the home; home-layout §6:350 notice|client|
|L286|Renderer localStorage → renderer localStorage; home-layout §6:350 notice|client|
|L287|desktop-lift-profile-plugins (unlike L286 this moves home directories)|yes|
|L288|Opt-in: only the endpoint editor on actual save; credentials §6:356 leave|not a conversion|
|L289|Derived/runtime rebasing on load; absolute expiry written on genuine token save, not on read; credentials §6:349 leave|not a conversion|
|L290|Client boolean → mode, then main-process preference; home-layout §6:350 notice|client|
|L291|Client localStorage daily usage split; home-layout §6:350 notice|client|
|L292|OS/keychain-dependent re-encoding; credentials §6:357 notice|client|
|L296|state-declared-schema, including raw additive-only entry point; no new stamp|yes|

## 5. Additions

### gateway.md — gateway-release-handed-off-receipts

- Datum / scope: `state.db` / each-home; start of owning gateway, not an instruction to perform a handoff. Introduced 0.22.6; last carried 1.0.2. The old durable receipt prevents restore **even when no work is in flight** (`v0.22.6:gateway/session_local_recovery.py:427–445`).
- Needed: existing `gateway.local_policy.v1:*` whose valid JSON `entry.session_id` joins the **current** physical target, target has non-NULL `session_key IS NOT` receipt route, target source positively identifies a messaging platform, and lineage (default `[owner]`) is a list of strings. Earlier moved segment alone is not due. Marker: the policy and legacy-binding keys for that owner no longer exist; no release stamp or positive date marker.

|First|Last|Behaviour|First source|
|---|---|---|---|
|0.22.6|0.23.0|For each moved row test `_messaging_platform(source)` locally.|`v0.22.6:gateway/session_local_recovery.py:427–445`; `v0.22.6:hermes_state_local.py:172–267`|
|0.23.1|0.23.2|`yuanbao` is no longer intrinsically a messaging lane: requires external registration. On a copied home without it, leave receipt and title alone.|`v0.23.1:gateway/config.py:217–268`; `git diff v0.23.0 v0.23.1 -- gateway/config.py plugins/platforms/yuanbao`|
|0.23.3|0.23.5|Build the allowed label set from platform values, bundled names/aliases and registry; pass set into the atomic binding operation. Exact membership matters: unlike direct `Platform(label)` normalization, padded/mixed-case stored source is not itself a member.|`v0.23.3:gateway/session_local_recovery.py:441–463`; `v0.23.3:persistence/sqlite/authority/_local.py:102–115`|
|0.23.6|1.0.2|DingTalk, Feishu, QQBot, WeCom (including callback), Weixin cease to be builtin lanes. Use only provable target registration/aliases. Indexed query at 1.0.0 keeps TEXT affinity on historical numeric IDs; the boot scan does not supply `target_ids`.|`v0.23.6:gateway/config.py:223–307`; `v0.23.6:gateway/session_local_recovery.py:498–524`; `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:14–44`|

1. After routing import and owner/provenance repair, before title displacement or local receipt restore, select the candidate map using `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:14–44`, in the staged authority store. Do not create an epoch or load plugins. Re-read inside the write unit. Unproven plugin source: retain and report `gateway-lane-identity`; do not classify by “not local”.
2. For each validated lineage deduplicate `[owner,*lineage]` in order. Copy the target tuple `(session_key,source,user_id,chat_id,chat_type,thread_id,display_name,origin_json,transport_profile)` including NULL values to other existing segment rows. Walk back along contiguous compression-ended predecessors to segment head; if owner differs and has a nonempty title, transfer only over empty/lower-ranked head title (equal wins at head). Clear both titles first, then set head title/source/hidden. Delete **only** both owner keys for successful handoffs, in the same transaction. Exact SQL `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:45–113`.
3. Stopped-means-stale: strip in-process epoch acquisition/assertion, never mutate live authority state; operate only on proven store. Non-determinism: none for known lanes. Fixtures for both variants: receipt O names current T on Telegram while stored route is local; lineage `[O,T]`, O not compression-ended, O has user title, T auto title. Expect O identity copied from T, title moved to T with source/hidden, two owner keys gone, unrelated receipt intact. Same route, missing current target or `lineage:42` → byte-identical. For set variant include an unavailable plugin name → no mutation; for older variant use target's own positive Platform evidence. Absorbs `0.22.5__0.22.6.stores.md:L51`.

### gateway.md — gateway-displace-superseded-bot-title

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

### state-backfills.md — admissions-compact-api-payload

- Datum / scope: `state.db` / each-home, only authorities serving API; trigger: start of API surface and terminal settlement. Introduced 0.22.1 (after 0.22.2 in data order); last carried 1.0.2. Needed: a `terminal`/`api` admission matches the tagged SQL prefilter **and** the pure transform below changes it. No status, age, PID or receipt repair. Completion marker = transformed payload bytes/shape on the qualifying row; never write a new global marker. No positive release marker from absence of candidates.

|First|Last|Behaviour|First source|
|---|---|---|---|
|0.22.1|0.22.1|API recovery walks all built authorities. Compact payload, canonical sorted compact JSON with `ensure_ascii=False,allow_nan=False`.|`v0.22.1:gateway/session_api_turn.py:292–312`; `v0.22.1:gateway/session_api_media.py:12–21,81–147`; `v0.22.1:hermes_state_runtime.py:28–35`|
|0.22.3|0.23.5|Narrow boot sweep to **serving** authorities. A retained, retiring authority is excluded. On a two-authority fixture with the same otherwise qualifying row, both are visited by 0.22.1 if built; only the serving authority is visited by 0.22.3. Storage-interface refactor preserves encoding.|`v0.22.3:gateway/session_api_turn.py:317–340`; `git diff v0.22.1 v0.22.3 -- gateway/session_authorities.py gateway/session_api_turn.py`; `v0.23.3:persistence/core/canonical.py:17–30`|
|0.23.6|1.0.2|Canonical text that cannot bind as UTF-8 gets ASCII-escaped serialization of the same value; not replacement characters.|`v0.23.6:persistence/sqlite/authority/_admission_owner.py:372–390`; `v0.23.6:persistence/sqlite/authority/_runtime.py:110–123`|

1. After admissions schema, at API adapter restart enumerate actual serving authorities. Copy SQL at `v1.0.2:persistence/sqlite/authority/_admission_owner.py:357–390`: `(media JSON type IS NOT NULL AND payload_json LIKE '%data:image/%') OR (history JSON type='array' AND request_id NOT LIKE 'responses:%')`, with both status/principal guards. Re-read each id with the same predicate before writing. Malformed input causing a tagged parse/shape error is not a license to discard bytes; report and do not certify.
2. `v1.0.2:session_rules/api_payloads.py:11–61`: if text is list and media truthy, visit image_url parts. Strictly decode committable base64 PNG/JPEG/GIF/WebP; consume next recorded SHA only for a decodable URL; replace only matching SHA-256 with `hermes-retained:<digest>`, keep other fields/order. If list-valued history and Python `not request_id.startswith('responses:')`, set it to JSON **null**, not deletion. Preserve other payload keys; on history-only change, populate text from `payload.get('text')` (can be null). Store only if either action changed the payload; leave `payload_digest`, retry identity, status and media unchanged. Preserve SQL LIKE vs Python prefix case semantics.
3. Repeat transform check until no writes, not until `LIKE` returns zero. Strip locks/runtime publication, not final candidate recheck. Stopped-means-stale: none; never settle nonterminal work or fabricate missing media. Never-guess: no filesystem/media/network lookup; do not expand service eligibility to a parked profile without evidence. Non-determinism: none. Fixtures for both variants: terminal API/non-Responses, history `[]`, PNG URL for `b'x'`, matching stored SHA → retained URI and null history; Responses preserves history; wrong digest/invalid base64 leaves URL alone; queued/foreign principal untouched. New variant: escaped unpaired surrogate in an otherwise transformable row round-trips exactly (old strict UTF-8 binding fails, atomic rollback). Absorbs `0.22.5__0.22.6.stores.md:L109`.

**Verification and membership for the three entries.** Across every release in `src/hermes_upgrade/__init__.py:8–33`, compare `git show TAG:<path>` for the named functions and callees, including absent files. AST comparisons of `compact_settled_api_payloads`, `release_handed_off_receipts`, and `release_superseded_bot_chat_at_boot` first find them at 0.22.1/0.22.6/0.22.6; all switch owner code at 0.23.3. Compare `git diff v0.23.2 v0.23.3 -- gateway/session_{api_media,local_recovery,bot}.py persistence/sqlite session_rules/api_payloads.py`; `git diff v0.23.5 v0.23.6 -- persistence/sqlite/authority/{_admission_owner,_runtime}.py`; `git diff v0.23.6 v1.0.0 -- persistence/sqlite/{authority/_runtime,gateway/_local_lineage}.py`. Do not treat type hints, log wording, indexed vs unindexed equivalent lookups or a storage API move alone as different encoded data.

|routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|gateway-release-handed-off-receipts|||||||||||||||||||||0.22.6|0.22.6|0.22.6|0.23.1|0.23.1|0.23.3|0.23.3|0.23.3|0.23.6|0.23.6|0.23.6|0.23.6|
|gateway-displace-superseded-bot-title|||||||||||||||||||||0.22.6|0.22.6|0.22.6|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.6|0.23.6|0.23.6|0.23.6|
|admissions-compact-api-payload|||||||||||||||||0.22.1|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.6|0.23.6|0.23.6|0.23.6|

### state-schema.md — §6 row

|Class / action|1.0.2 and oldest shape|Verdict|
|---|---|---|
|Recovery: updater's post-update snapshot selection and epoch-safe restore (distinct from SQLite holder salvage)|`v1.0.2:hermes_cli/update_cmd_maint.py:592–657` still checks damaged SQLite but **no** longer restores the newest valid *historical* snapshot: requires verified same-run, same-home image, skips unreadable/unproven damage. `git diff v0.23.5 v0.23.6 -- hermes_cli/update_cmd_maint.py`. A damaged image can block later store steps; stop instead of reporting migration success or rolling valid later rows back.|**notice** `state-snapshot-recovery`: “This state database is damaged. No verified snapshot from this update was established; preserve the database and review its backups before upgrading.” Never reintroduce automatic rollback to an arbitrary old snapshot.|

### state-backfills.md — §6 row

|Class / action|1.0.2 and oldest shape|Verdict|
|---|---|---|
|In-flight reconciliation and retention: dead delegation owner, partial batch results, restart replay and age cutoff|`v1.0.2:agent/subagents/background.py:219–348`, `v1.0.2:persistence/sqlite/authority/coordination.py:541ff`; still operates on old delegation records after declared schema repair, with evidence of a dead owner; missing per-child evidence yields unknown, not invented success. Replay needs a real owner/consumer; no schema conversion consumes the replay result.|**leave**, not a requirement to re-enqueue or complete children offline.|

### home-layout.md — details for the existing §6 Desktop notice

|Class / action|1.0.2 and oldest shape|Verdict|
|---|---|---|
|Client-owned runtime data: workspace collapse set, keep-awake boolean and unsplit metrics buffer (expand the desktop-client row)|Yes: `v1.0.2:apps/desktop/src/store/layout.ts:186–208` reads the old string array only absent a modern key; `v1.0.2:apps/desktop/src/store/keep-awake.ts:27–45,67–72` accepts an old boolean; `v1.0.2:apps/desktop/src/store/desktop-metrics.ts:837–875` accepts legacy `today`/`pending`, preserves existing days and only clears the old blob after day/meta readback. None supplies input to a home schema step. First-contact preference seeding is client-driven even when the destination is inside the home (`v1.0.2:hermes_cli/ui_preferences.py:302–346`).|**notice** `desktop-client`: “Open the original Desktop client to settle workspace, keep-awake, usage-buffer and synced preferences; no localStorage or keychain was modified.”|

**Additional absorbs pointers:** `gateway-release-handed-off-receipts` also absorbs `1.0.0__1.0.1.stores.md:L141`; `gateway-displace-superseded-bot-title` also absorbs `1.0.0__1.0.1.stores.md:L142`. Those two prior-release execution lines make the final spec's omission particularly visible (`git diff v1.0.1 v1.0.2 -- gateway/session_authority.py gateway/session_bot.py gateway/session_local_recovery.py`). The complete per-pair spec is not a guarantee of an exhaustive runtime call graph.

## 6. Corrections

1. **gateway.md / credentials.md, `pairing-merge-directories`**: duplicate executable ID, conflicting final first-variant cells (0.21.6 vs 1.0.0). Replace the gateway entry and membership row with a dependency on the credentials entry, which includes the 1.0.0 deployment-path selection; keep only one invocation of `v1.0.2:gateway/pairing.py:354`. Reproduce with `python3 upgrade-tool/docs/catalogue/check_catalogue.py --plan 1.0.2` and `git diff v0.23.6 v1.0.0 -- gateway/pairing.py`.
2. **gateway.md, `local-adopt-untracked-compression`**: the 0.22.3–0.23.0 row describes the inner adopter but misses changed applicability. Split at 0.22.6 (cells for 0.22.6, 0.22.7, 0.23.0 become 0.22.6). Add: “Boot enumerates open/missing or compression-ended tips, pending admissions or stored close; other receipts remain eligible on actual restore. A missing origin profile may be supplied from already matched home/route; an explicitly different one cannot be overwritten.” Evidence `git diff v0.22.5 v0.22.6 -- gateway/session_local_recovery.py gateway/session_local_adoption.py`; `v0.22.6:gateway/session_local_recovery.py:93–123,402–411,448–453`. Carry selector forward with later adopter variants.
3. **kanban.md / state-backfills.md, `projects-session-repo-root` / `sessions-project-root`**: identical state.db write behind one Projects discovery call, not two migrations. Keep `sessions-project-root` for the state.db mutation, make the projects catalogue refer to it; discovery itself remains §6. Preserve kanban.md's **0.20.1 variant** in the surviving entry: now require a valid top-level before using the common dir, normalize its separator spelling to Git's on Windows. Set surviving cells for 0.20.1–0.21.2 to 0.20.1; don't rewrite already populated nonempty roots. `git diff v2026.8.3 v2026.8.13 -- tui_gateway/git_probe.py`; `v1.0.2:tui_gateway/methods_projects.py:335`, `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612–619`; compare kanban.md:157–169 and state-backfills.md:175–186.

## 7. Unknowns

- For an individual installation, which third-party platform names the target registry would resolve, which Desktop userData/keychain is the owner, or whether an API adapter served a particular parked profile cannot be inferred just from the presence of a SQLite file. Report rather than impersonate these owners (`v1.0.2:gateway/session_local_recovery.py:519–533`, `v1.0.2:gateway/session_api_turn.py:333–334`, `v1.0.2:apps/desktop/electron/gateway-connections-store.ts:790–825`). These are input-dependent UNKNOWNs, not missing historical routines.
