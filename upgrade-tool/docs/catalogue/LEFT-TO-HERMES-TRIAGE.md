# What a large upgrade can finish on the original machine

## 1. Summary

The upgrade tool can do all the work in 12 cases and part in 11 more. Another 25 cases concern damaged, inaccessible or contradictory data. In 34 cases it can only explain what remains. Including unfinished parts and three committed-save outcomes (C57, G29, Q08), there are 48 possible warnings: 20 differences or possible differences from an ordinary update, and 28 that also apply to an ordinary update. These counts describe situations, not messages every installation sees. S22 warns about the narrowed scan of S10 damaged input; it is not a second damage category.

A long jump is not equivalent to opening the oldest files with the newest program. Each intermediate version must apply its own rules before replacing a version number, ownership record or one-time flag. An upgrade from 0.22.0 still passes through 0.22.2 before 0.22.1. It cannot retroactively run earlier steps that had already disappeared.

The columns count complete fixes, partial fixes, input problems, warning-only cases, all possible warnings including partial fixes, and possible differences among those warnings.

|Area|Full|Part|Input|Warning only|All warnings|Different|What you may notice|IDs|
|---|---|---|---|---|---|---|---|---|
|Configuration|4|3|1|1|5|4|Settings and installed plugins are recognized locally; some browser and tool choices can depend on the old launch.|C12 C21 C34 C45 C49 C52 C55 C57 C58 C01|
|Credentials|2|4|4|5|9|2|Profile inheritance and sign-in records use local proof; a missing account binding may need a fresh sign-in.|A01 A02 A03 A08 A09 A12 A19 A26 A28 A29 A30 D03 H12 H13 H30|
|Plugins and skills|2|1|1|5|6|2|Stock skill history is available; cloud sync and old client drafts are not reconstructed.|H05 H06 H07 H08 H09 H14 H15 H29 D06|
|Scheduling|1|1|4|5|6|1|The current clock fixes schedule entries, not missed sends or earlier alerts.|J06 J07 J09 J10 J11 J14 J16 J17 J19 J20 J21|
|Messaging gateway|0|2|0|1|4|3|Known routes move; uncertain plugin routes keep their old ownership.|G04 G09 G28 G29|
|Rooms|2|0|3|0|0|0|The same computer can move its rooms but cannot prove a lost former identity.|G11 G12 G13 G15 H22|
|Kanban|1|0|2|3|3|3|Previously parked tasks can regain timers; unresolved worker conversations and externally pinned boards get warnings but no offline rewrite.|K01 K06 K10 S01 K13 K14 K15|
|Conversation store|0|0|7|5|6|2|Broken records stay isolated; contradictory version rows hold only their store, and partial API image correspondence runs one tagged sweep.|S04 S06 S07 S09 S10 S11 S21 S22 S23 Q01 Q06 Q08 Q09|
|Search index|0|0|2|1|1|0|The retired tokenizer is not needed for final search; damaged indexes may need repair.|F04 F05 F06|
|Memory providers and other stores|0|0|1|8|8|3|Provider files stay local; old cloud transfers will not run automatically.|O09 O10 O11 O12 O13 O14 O15 O16 O18|
|Total|12|11|25|34|48|20|||

**Left for Hermes — updater snapshots (decided 2026-12-12).** The tool neither creates nor prunes pre-update quick snapshots or full ZIPs; later explicit readers still accept retained copies. No old-format conversion is lost and no notice is owed. See [WRITERS](WRITERS.md#updater-pre-update-snapshots--writer-inventory-and-exclusion).

**O01:** From 0.22.1, the whole response constructor data unit runs on every recognized existing store, including dormant request-profile stores; D2 still gates creation and chmod to a modeled START. `put`/`get` mutations remain live. No new notice or input problem.

**D1 recount (2026-12-12):** no counted residual is fully eliminated by an unambiguous eager row. Dormant recognized display sessions, extant topic families and partial verification ledgers are new work, not additional kinds of warning or repairs of damaged inputs. Round 12: O01 is widened, but not a counted residual or new notice; `jobs-redact` was already pulled in when masks are known, and its unresolved J13 case is unchanged. Pool allocation/save guards change no counted classification. Counts remain unchanged.

**Registry recount (2026-12-22):** the totals now equal the 48 rows of [PASSES §4](PASSES.md#4-notices), 28 of kind (a) and 20 of kind (b). Added: H08, C58 and Q09 as warning-only cases, and G29 and Q08, which like C57 are committed outcomes and no cases of their own.

## Scoped audit reports (not §4 notices)

|Audit|Numbered register class|Outcome|
|---|---|---|
|A31|Scoped owed input|One missing applicable sign-in store without a proved seeding START; no empty store or fake sign-in.|
|Q07|Scoped input problem / declared deviation|Pending SQLite write to an original with failed integrity or non-database bytes: preserve that family, report path once, continue other stores/homes. State quarantine stays separate.|
|A33|Scoped order hold|Unknown once-only pool visit order; withhold only unproved interacting grant components, one report per provider.|
|A32|Committed outcome|Proved same-account fold at 0.21.1, named by provider only, after commit; separate from A08.|

**Recount:** A31 owed input and A32 committed outcome remain; Q07 adds one general scoped SQLite input problem and A33 adds one scoped ordering hold outside the area-subtotal rows. J24 is retired; it never counted in damaged-input or §4 columns.

## Silent no-write slots: long jumps

|ID|What remains on the final release|
|---|---|
|J12|`jobs-desktop` is no-write. 1.0.2 still sends the owner-scoped pause from the mounted Routines pane, not from scheduler startup. From 1.0.0 normalized terminal rows are refused (except recoverable recurring errors); an enabled due row with padded `completed` may still fire because due/claim uses raw state. No notice for this damaged shape. See [cron §3](cron.md#jobs-pause-legacy-bot-routines).|
|G08|`slack-adoption` is no-write. At 1.0.2 the old DM can still be claimed by the first eligible scoped lookup, including a boot watcher processing a pending handoff (possible from 0.21.4). A channel needs matching workspace proof. Keep the old key: a live transport/thread chooses the claimant. See [gateway §3](gateway.md#routing-adopt-slack-peer).|
|G22|`telegram-open` stays no-write in this round’s plan; EAGER separates the existing-family conversion from absence and live writes. In 1.0.2 a real enable/bind/preparation or missing-`profile_name` feature read still rebuilds stock v1/v2 tables; an already profiled table with a non-canonical or missing FK is not rebuilt. Missing tables read empty. No notice. See [gateway §3](gateway.md#telegram-topics-v2).|
|K08|`tui-reclaim` is no-write. At 1.0.2 the actual session’s poll still rekeys eligible marked lineages, with destination winning. From 0.23.6 a subscription relying solely on an excluded unmarked worker-created compression child of an ordinary chat stays at its original key; exact-ID poll or retention can still act. K13 reports proved lost reachability, without offline rekey. See [kanban §3](kanban.md#kanban-tui-subscription-reclaim).|
|S01|`worker-retag` is no-write. After 0.22.2 in DATA order the helper has no production caller, through 1.0.2. Untouched `cli` rows can still appear among chats; use S01 for unresolved recognizable candidates, including extinct named boards under the tagged prefix match. See [state-backfills §3](state-backfills.md#sessions-kanban-worker-source).|
|S05|`project-roots` is no-write. At 1.0.2 an owning writable Projects refresh with usable live Git may fill NULL/empty roots on exact-cwd rows (including archived siblings, with a nonarchived seed); an archived-only cwd or a foreign read-only browse cannot do so. No peer inference, no notice. See [state-backfills §3](state-backfills.md#sessions-project-root).|

S01 remains the existing warning (and scoped refusal guard); it is listed here for the no-write slot, not counted again. J12 is not an offline damage diagnostic.

## New residuals and damage

|Audit|Outcome|Scope|
|---|---|---|
|S22|NOTICE (b)|From 0.21.4 the writable display scan starts at zero and omits active/compacted rows with nonpositive IDs. Earlier full reads could fill the slots; 1.0.2 does not. These IDs are damaged input (S10); neither pass nor warning renumbers or fills them.|
|S23|NOTICE (b)|The final reopen still marks eligible children but excludes older same-key children with explicit branch/delegate provenance, tool source or an earlier start. Capture the old reset boundary before any selected reopen clears it. No standalone writer.|
|G28|NOTICE (b)|A proved multiplex-served named profile can retain pending, attempting or failed replies in its own ledger. From 0.21.5 the gateway reads its process-home ledger. A real separate launch can still read the profile’s ledger; never move rows or spend attempts offline.|
|K13|NOTICE (b)|The final live session poll still reclaims reachable marked descendants. A stored subscription reached only by the older preferred walk stays under its exact original ID. Only the ordinary explicit-slug poll’s available, local SQLite family supplies a witness; no owner election or cursor change.|
|K14|INPUT-ERROR|Distinct named board entries on one device/inode are held as a group before preflight. Stock mutates that shared file in place, but staged replacement would split it. This is scoped damage, not a §4 notice.|

Q01 now covers the versioned early pre-open gates in state-schema §3 (including later continuation); naming the quarantined store is a scoped damage diagnostic, not another warning. Projects and Discord absent stores are left to requests/live readiness; existing DDL remains class (c). API and metrics START-only effects remain capability/launch-gated; isolated existing-store declarations are separate; live receipt emission, lazy RPC reservation and service actions are not offline work.

K15 is a scoped owed selection hold, counted separately from input problems and §4 notices. One report per affected home: “Kanban board selection could not be determined; boards were left for Hermes.” No Kanban writes in that home.

O18 adds one input-problem type: duplicate run ID blocks the named unique index. Keep earlier committed ADDs and both rows, no post-index chmod or registry notice.

### Decision register

I = installation data, including Hermes-owned marker files. R = constants and rules copied from that target, not today’s defaults. M = machine information read at conversion (or new entropy where the release generates it). U = unavailable input. The first audit remains the source for original line ranges and release windows. This register includes the earlier approved decisions and the round-2 worker/damage corrections; the summary counts notices separately from silent deferrals.

|ID|Old|New|Inputs|Reason|
|---|---|---|---|---|
|C12|BLOCKS|PULL-IN|I raw provider list; R normalizer|Only literal fields drive the rewrite. Resolve no secrets; separately guard pool ownership.|
|C21|LOST|PULL-IN|I manifests, exclusions; R name rules|Directory discovery does not execute plugins.|
|C34|LOST|PULL-IN|I YAML definitions; R presets and renderer|A rendered text comparison needs no model or secret resolution.|
|C45|LOST|PARTIAL|I explicit and known lists; R configurable keys; U registry|An installed directory does not establish a registered toolset.|
|C49|LOST|PULL-IN|I YAML and home dotenv; R retired runtime|A shell-only value has no binding to remove.|
|C52|LOST|PARTIAL|I scoped dotenv, YAML, PM layout; R conversion keys; M home and platform; U old cwd or launch-only values|Unresolved PATH keeps stamp below 52 and leaves later rungs of that home owed; a proved PM-contained executable is skipped without debt.|
|C55|BLOCKS|PARTIAL|I pre-stamp YAML, gateway JSON and dotenv; R platform rows; U managed or launch-only settings|Only affirmative use may survive the split as a use mark.|
|C01|BLOCKS|INPUT-ERROR|I YAML and newest good copy; R read guard|A fallback is not the document to migrate.|
|A01|BLOCKS|PARTIAL|I profile roster, tombstones, root dotenv; R identity rules; U creation era|A missing file does not date a profile.|
|A02|BLOCKS|INPUT-ERROR|I dotenv bytes; R decoder; U managed backend|An encoding repair differs from a denied read.|
|A03|BLOCKS|INPUT-ERROR|I auth envelope; R legacy formats|Parse failures and I/O errors take different paths.|
|A08|LOST|PARTIAL|I root/profile grants and singletons; R old matching order; U era|Only a proved early conversion may use the broad fallback.|
|A09|BLOCKS|PARTIAL|I both pools and singleton files; R builtin set; U executed provider profile|The heal reads a registered profile, not an arbitrary manifest field.|
|A12|LOST|INPUT-ERROR|I custom endpoint text; R URL normalization|An all-slash value names no server.|
|A19|LOST|NOTICE|I client file and evidence sidecar; U former issuer|A malformed or ambiguous binding cannot authenticate a former association.|
|A26|LOST|NOTICE|I extracted adapter files; R extraction list; U successor reader|Installing a replacement is not evidence that it accepts a grant.|
|A28|LOST|NOTICE|I session directory presence; U messaging client|The external client owns session interpretation.|
|A29|LOST|NOTICE|I cache file; U provider refresh|Retirement did not promise a replacement cache.|
|A30|—|INPUT-ERROR|I provider slice; R target priority normalization|Duplicate IDs that do not converge are damage. Publish no changes for the affected slice.|
|D03|LOST|NOTICE|U Desktop userData and keychain; R policy|A locked store can defeat even the real one-shot attempt.|
|H12|LOST|PULL-IN|I successful local claim and marker; R marker locations; M user home and platform|The release writes a plain Hermes marker after a successful grandfather, not a keychain credential.|
|H13|LOST|PARTIAL|I local and shared auth plus messages; R guest criteria; U launch selection|Only a specific local Desktop owner can qualify.|
|H30|STILL-WORKS-IF|PULL-IN|I reservation and guest records; R strict boolean; M user home and platform|Serve boot consumes a recorded reservation only for an already stamped guest.|
|H05|STILL-WORKS-IF|PULL-IN|I installed packages and hub lock; R stock trees, hash and exclusion tables; M clock and path syntax|Stock fingerprints and optional provenance can be matched without running a skill.|
|H06|LOST|PULL-IN|I stock manifest, active and archived names; R target stock inventory|Use the historical list, not the final bundle.|
|H07|LOST|NOTICE|I local sync state; U remote manifest|A connected historical sync could have adopted subscriptions.|
|H09|LOST|NOTICE|I legacy exporter lines and selector; R key matching|The real writer also treats an existing blank assignment as defined.|
|H14|LOST|INPUT-ERROR|I profile.yaml and roster; R role|The historical role writer recreates malformed metadata.|
|H15|LOST|PARTIAL|I guide marker, profile roster and sessions; U Desktop launch|Evidence of past use is not a choice of launch profile.|
|H29|LOST|NOTICE|I meeting pointer; U active client|A stopped process cannot transfer a meeting.|
|D06|LOST|NOTICE|U client journal; R limits and validation|The client itself drops invalid or excess snapshots.|
|J06|LOST|NOTICE|I drift flag; R retired guard; U live alert|The old flag never guaranteed an alert or later cleanup.|
|J07|LOST|NOTICE|I job snapshot; R routing rules; U user pin|A real upgrade also retires automatic snapshot routing.|
|J09|LOST|NOTICE|I claimed mail; U delivery acknowledgement|Retry could duplicate an actual send.|
|J10|STILL-WORKS-IF|PULL-IN|I jobs and occurrence rows; R schedule semantics; M clock and zone|The due scan uses conversion time, not the original creation zone.|
|J11|LOST|PARTIAL|I raw timestamps and pins; R older guards; M now; U past clock or override|Apply the historical guard now; do not simulate elapsed ticks.|
|J20|—|INPUT-ERROR|I non-object item in bare or enveloped suggestions array; R request lookup order|Different live requests can fail or save the whole array with the junk retained. Preserve bytes, report scoped damage, no notice.|
|J19|—|INPUT-ERROR|I executions SQL and actual status CHECK; R exact first replacement|Preserve unchanged declaration on proved rejection. Unknown is reported as unknown, with tagged literal rebuild, not J19.|
|J21|STILL-WORKS-IF|NOTICE|I old queued mail grammar and scoped receipt evidence; R canonical-only handoff|Former fallback is gone; successful handoff requires live canonical owner. Same on an ordinary update; no failure claim.|
|J14|BLOCKS|INPUT-ERROR|I jobs bytes; R tolerant parser|Some malformed containers have an explicit automatic repair.|
|J16|LOST|NOTICE|I terminal mail, ledger and latest job; U lost outcome|The old transition is not rerun by boot.|
|J17|BLOCKS|INPUT-ERROR|I pending records; R ordering key|Sorting can fail before per-record handling.|
|G04|BLOCKS|PARTIAL|I directories, routing DB and JSON; R cold paths; M actual paths; U process-only scope|Use the real namespace; old path aliases do not prove a launch.|
|G09|BLOCKS|PARTIAL|I lineage and platform; R builtin lane tables; U plugin registration|Run the historical builtin test before a platform leaves core.|
|G11|BLOCKS|INPUT-ERROR|I source stores and receipt; R import savepoint|Absence is not a failed open.|
|G12|STILL-WORKS-IF|PULL-IN|I identity, source fences and destination; M OS subject and clock; R authority naming|The owner comes from the current OS, not a live login.|
|G13|LOST|INPUT-ERROR|I former authority and identity file; M UUID; U lost identity|Generating an ID cannot prove ownership of preexisting rooms.|
|G15|BLOCKS|INPUT-ERROR|I event log and cursor; R bounded replay|A stalled page cannot supply missing events.|
|H22|STILL-WORKS|PULL-IN|I physical root identity; R validator; M platform and random UUID|Publish a stable identity on actual first demand, not a guessed former ID.|
|K01|BLOCKS|INPUT-ERROR|I board file, WAL, schema; R rebuild list|Administrative salvage is not unconditional startup.|
|K06|LOST|PULL-IN|I task and latest event; R marker grammar; M configured or local zone|Use server time zone at first ADD, not the zone at park time.|
|K10|—|NOTICE|I persisted startup-selected pin; R target resolver; M physical installation boundary|The real startup can open this destination; the tool never follows it. No access to its store is needed to tell the user.|
|S01|BLOCKS|NOTICE|I CLI cwd and prefix receipts, recognizable workspace paths/pin; U default-spawn call, dispatcher scope and selected prefix|No persisted evidence authorizes the sweep. Preserve source/receipt and evaluate read-only candidates independently.|
|S04|LOST|NOTICE|I source IDs and retirement set; R import constraints; U user selection|An older permissive optional importer did not imply a requested import.|
|S06|LOST|NOTICE|I parent and worker child, adoption marker; R compression boundary; U adoption intent|A changed traversal rule does not itself persist a join.|
|S07|BLOCKS|INPUT-ERROR|I cursor and done key; R integer parser|A corrupt cursor is not zero.|
|S09|BLOCKS|INPUT-ERROR|I message IDs; R by-ID SQL|Ambiguous IDs can modify another session.|
|S10|LOST|INPUT-ERROR|I display holes; R positive cursor|Pagination omits nonpositive IDs.|
|S11|—|INPUT-ERROR|I model_config and edges; R JSON guards|Continue under tagged guards and publish normal eligible stamp; a tagged failed reopen is not a skip. Independent work continues. The next stock stamp-capable open can close the retained rung.|
|S21|—|INPUT-ERROR|I terminal API text parts and ordered media; R one iterator per reached sweep|Publish tagged partial result, report store only; no veto.|
|Q01|BLOCKS|INPUT-ERROR|I database family and snapshots; R repair gates; U unrecorded epoch|Restore authority changed across releases. Final header quarantine moves entries; hold malformed catalogue until staged repair is safe.|
|Q06|—|INPUT-ERROR|I all typed schema_version rows; R first-row read / whole-table write|Disagreement holds only this store family byte-for-byte; report its identity. Equal duplicate values are ordinary.|
|F04|BLOCKS|INPUT-ERROR|I index definitions and shadows; R fail-open and rebuild paths|Fail-open is not permission to erase unknown tables.|
|F05|LOST|NOTICE|I exact native family, viable frontier or native detach; R tokenizer policy; U native extension|Carried targets only. Users staying on a capable release through 0.23.0 can run explicit optimize; clean retirement ends the notice.|
|F06|BLOCKS|INPUT-ERROR|I consumed progress and trash objects; R maintenance guards|Existing unrelated names cannot be reused. A full rebuild that discards a frontier is not a consumer of it.|
|O09|LOST|NOTICE|I legacy pickle presence; U client device keys|The adapter deletes rather than imports the old format.|
|O10|LOST|NOTICE|I shard files; U provider and embedding model|Schema migration is not vector generation.|
|O11|LOST|NOTICE|I pending rows; R oldest-first cap; U provider and network|The old provider could enqueue pending messages before extraction.|
|O12|LOST|NOTICE|I legacy pin; U interactive choice|Setup writes on confirmation, not mere update.|
|O13|LOST|NOTICE|I prior history; U remote owner and API|An authorized older session could transfer local history.|
|O14|LOST|NOTICE|I memory files and peer mapping; R routing; U cloud access|A previously authorized peer could receive files at session startup.|
|O15|LOST|NOTICE|I legacy config; R fallback order; U successor|The old reader did not write the fallback into a home.|
|O16|LOST|NOTICE|I plugin-owned store; U SDK and schema|Core storage paths do not define plugin migrations.|

## 2. Decisions and input readers

Each reference block covers the named inputs, original trigger, and the same ID in §§3–5. F = 0.20.0; Z = 1.0.2; P and R followed by a line number in a source locator mean PASSES.md and RECONCILE-coverage.md. The cited catalogue line numbers refer to the committed audit baseline, not parallel edits. A release body is not itself proof that an update calls it. In particular a command, client operation or service request is not a guaranteed startup conversion.

### C12 — Custom providers #12

**PULL-IN** · `config.md:87–96,428; P1135,1089` · F+. I raw provider list; R normalizer. Only literal fields drive the rewrite. Resolve no secrets; separately guard pool ownership.

The old hold applies to dependent pool binding, not to the raw list writer.

Readers and boundaries: `v1.0.2:hermes_cli/config_migrations.py:192` · `v1.0.2:hermes_cli/config_providers.py:290` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v2026.8.3:hermes_cli/config_migrations.py:76-143` · `v2026.8.16:hermes_cli/config.py:1286-1321` · `v2026.8.19:hermes_cli/config.py:1348-1597` · `v2026.9.11:hermes_cli/config_providers.py:184-295` · `v2026.9.21:hermes_cli/config_providers.py:186-300` · `v1.0.2:hermes_cli/config_providers.py:130-157`.

### C21 — Plugin enablement #21

**PULL-IN** · `config.md:120,428; P1084,1135` · F–0.21.4 unstamped. I manifests, exclusions; R name rules. Directory discovery does not execute plugins.

Apply the conversion at its own gate; §3 gives the decision procedure and release limits.

Readers and boundaries: `v2026.8.3:hermes_cli/config_migrations.py:311` · `v2026.9.24:hermes_cli/config_migrations.py:759` · `v1.0.2:hermes_cli/config_migrations.py:388` · `v1.0.2:hermes_cli/config_migrations.py:1103` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v2026.8.3:hermes_cli/config_migrations.py:340-366` · `v1.0.2:hermes_cli/config_migrations.py:360-397`.

### C34 — Personality reset #34

**PULL-IN** · `config.md:148,428; P1135` · 0.20.1+. I YAML definitions; R presets and renderer. A rendered text comparison needs no model or secret resolution.

Apply the conversion at its own gate; §3 gives the decision procedure and release limits.

Readers and boundaries: `v2026.8.13:hermes_cli/config_migrations.py:647` · `v1.0.2:hermes_cli/config_migrations.py:508` · `v1.0.2:hermes_cli/personality.py:47` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v2026.9.14:hermes_cli/personality.py:15-99` · `v1.0.2:hermes_cli/personality.py:15-99`.

### C45 — Connections #45

**PARTIAL** · `config.md:212,428; P1084,1135` · 0.21.4+. I explicit and known lists; R configurable keys; U registry. An installed directory does not establish a registered toolset.

Residual: Eligible explicit list with no static witness but an unresolved plugin key and no recorded decline. The older caller could decide this with the missing input. Without it, preserve the affected evidence; see §§3 and 5(b).

Readers and boundaries: `v1.0.2:hermes_cli/config_migrations.py:637` · `v1.0.2:hermes_cli/config_migrations.py:1113` · `v1.0.2:hermes_cli/config_migrations.py:1146`. `v2026.9.21:hermes_cli/config_migrations.py:561-600` · `v2026.9.21:hermes_cli/tools_config.py:154` · `v2026.9.21:hermes_cli/tools_config.py:496` · `v1.0.2:tools/toolsets.py:766-776` · `v1.0.2:tools/toolsets.py:882` · `v1.0.2:hermes_cli/toolset_scope.py:10` · `v1.0.2:hermes_cli/config_migrations.py:637-673` · `v2026.9.21:hermes_cli/plugins.py:1671-1675` · `v1.0.2:hermes_cli/plugins.py:1046-1104`.

### C49 — Vercel #49

**PULL-IN** · `config.md:230,428; P1083,1135` · 0.21.6+. I YAML and home dotenv; R retired runtime. A shell-only value has no binding to remove.

Apply the conversion at its own gate; §3 gives the decision procedure and release limits.

Readers and boundaries: `v1.0.2:hermes_cli/config_migrations.py:731` · `v1.0.2:hermes_cli/config.py:1186` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v0.21.6:hermes_cli/config_migrations.py:665-683` · `v1.0.2:hermes_cli/config_migrations.py:731-750`.

### C52 — Browser #52 and first save

**PARTIAL** · `config.md:59–63,244–246,428; P1082,1135` · 0.22.6+. I scoped dotenv, YAML, PM layout; R conversion keys; M home and platform; U old cwd or launch-only values. Relative browser paths need the original base directory.

Residual: Undecided destination with relative profile or executable needing unknown cwd, or locally recorded unresolved reference to a launch-only value. The older caller could decide this with the missing input. Without it, preserve the affected evidence; see §§3 and 5(b).

Readers and boundaries: `v1.0.2:hermes_cli/config_migrations_browser.py:22` · `v1.0.2:hermes_cli/config_migrations_browser.py:155` · `v1.0.2:hermes_cli/config_version_stamp.py:90` · `v1.0.2:hermes_cli/post_update.py:89` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v0.22.6:hermes_cli/config_migrations_browser.py:12-201` · `v1.0.2:hermes_cli/config_migrations_browser.py:22-122`.

On an unresolved PATH conversion (relative profile needing release cwd, unknown PM roots, or an executable not proved outside them), preserve the source and deciding dotenv bytes/mode and stop this home’s stamp before 52 (at most 51; leave an unstamped home unstamped if no eligible prefix was saved). Report C52 once as completed with data left behind: #52 and all later rungs of this home are owed to Hermes. Never lower an already higher stamp. At 52 or higher later releases do not requeue this rung; #52 is not stamp-independent (`v1.0.2:hermes_cli/config_migrations.py:1067–1069,1103–1113,1145–1148`). An executable inside a proved PM store is the tagged skip, not debt; the stamp can advance.

### C55 — Split-use proof #52/#55

**PARTIAL** · `config.md:59–63,246,264,428; P1082,1100,1135` · 0.22.6+; Labs 0.23.6+. I pre-stamp YAML, gateway JSON and dotenv; R platform rows; U managed or launch-only settings. Only affirmative use may survive the split as a use mark.

Residual: Pre-split eligible row with unresolved referenced credential or overlay that can flip the use test after all vetoes. The older caller could decide this with the missing input. Without it, preserve the affected evidence; see §§3 and 5(b).

Readers and boundaries: `v1.0.2:hermes_cli/left_core_migration/migrate.py:130` · `v1.0.2:hermes_cli/left_core_migration/migrate.py:142` · `v1.0.2:hermes_cli/left_core_migration/migrate.py:294` · `v1.0.2:hermes_cli/config_migrations.py:844` · `v1.0.2:hermes_cli/config_version_stamp.py:92` · `v1.0.2:hermes_cli/config_migrations_browser.py:167` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v0.22.6:hermes_cli/left_core_migration.py:219-238` · `v0.23.6:hermes_cli/config_migrations.py:816` · `v1.0.2:hermes_cli/left_core_migration/feature_use.py:99-118` · `v1.0.2:hermes_cli/left_core_migration/platform_use.py:62-79` · `v1.0.2:hermes_cli/left_core_migration/platform_use.py:152-182` · `v1.0.2:hermes_cli/config_migrations_browser.py:83-89`.

### C01 — Unreadable live YAML

**INPUT-ERROR** · `config.md:423,284–296` · F+. I YAML and newest good copy; R read guard. A fallback is not the document to migrate.

Effective load can use memory or newest good mapping, not migrate the broken document. Config-migration cannot publish; left-core, pool-open, jobs-scan and topology cannot treat fallback defaults as the intended file.

Readers and boundaries: `v1.0.2:hermes_cli/config.py:1912` · `v1.0.2:hermes_cli/config_backups.py:130` · `v1.0.2:hermes_cli/config.py:1160`. `v1.0.2:hermes_cli/config.py:1186-1205` · `v1.0.2:hermes_cli/config_backups.py:130-153`.

### A01 — Undated missing profile dotenv

**PARTIAL** · `credentials.md:47–59,490; P1120` · F–0.22.5. I profile roster, tombstones, root dotenv; R identity rules; U creation era. A missing file does not date a profile.

Residual: Eligible absent destination, root source present and competing admissible eras give different content or eligibility. Avoid an irreversible era choice even if a later reader would accept the result.

Readers and boundaries: `v0.22.5:hermes_cli/profiles.py:1557` · `v0.22.6:hermes_cli/profiles.py:1481` · `v1.0.2:hermes_cli/profiles.py:1489` · `v1.0.2:hermes_cli/update_cmd_maint.py:1096`. `v2026.8.3:hermes_cli/profiles.py:1229-1278` · `v2026.8.31:hermes_cli/profiles.py:1419-1470` · `v2026.9.21:hermes_cli/profiles.py:333-350` · `v0.23.4:hermes_cli/profiles.py:485-511`.

### A02 — Unreadable or managed dotenv

**INPUT-ERROR** · `credentials.md:73,86; P1082–1083` · F+. I dotenv bytes; R decoder; U managed backend. An encoding repair differs from a denied read.

Startup independently repairs BOM UTF-16 and NULs, not UTF-32 or invalid encodings. Unreadable does not mean absent. Losing a binding can change config-rung-52, relay-convert-exporters or pool-prune-borrowed-grants.

Readers and boundaries: `v1.0.2:hermes_cli/env_loader.py:800` · `v1.0.2:hermes_cli/config.py:2238`. `v1.0.2:hermes_cli/env_loader.py:800-855`.

### A03 — Corrupt auth envelope

**INPUT-ERROR** · `credentials.md:433,41; R33,41,61` · F+. I auth envelope; R legacy formats. Parse failures and I/O errors take different paths.

Read can preserve corrupt bytes but cannot reconstruct credentials. auth-normalize-envelope, oauth-consolidate-forks and pool-open must not replace the authoritative file with empty data or root fallback.

Readers and boundaries: `v1.0.2:hermes_cli/auth.py:720` · `v2026.8.3:hermes_cli/auth.py:1194` · `v1.0.2:hermes_cli/auth.py:737` · `v1.0.2:hermes_cli/auth.py:1384`. `v1.0.2:hermes_cli/auth.py:720-764`.

### A08 — Undatable broad fork collapse

**PARTIAL** · `credentials.md:490,153–167` · 0.21.1 only. I root/profile grants and singletons; R old matching order; U era. Only a proved early conversion may use the broad fallback.

Residual: Unmatched distinct OAuth candidates where the 0.21.1 fallback alone would discard one and eligibility cannot be dated. Avoid an irreversible era choice even if a later reader would accept the result.

Readers and boundaries: `v2026.9.7:hermes_cli/auth_oauth_grants.py:186` · `v2026.9.11:hermes_cli/auth_oauth_grants.py:270` · `v1.0.2:hermes_cli/auth_oauth_grants.py:748`. `v2026.9.7:hermes_cli/auth_oauth_grants.py:150-231` · `v2026.9.7:hermes_cli/auth_oauth_grants.py:324-444` · `v2026.9.7:hermes_cli/auth_oauth_grants.py:461-529`.

### A09 — Plugin grant consolidation

**PARTIAL** · `credentials.md:160–167,253–256,441; P1137` · 0.23.6+. I both pools and singleton files; R builtin set; U executed provider profile. The heal reads a registered profile, not an arbitrary manifest field.

Residual: Distinct candidate stores with matching forkable OAuth material for a provider whose single-use declaration cannot be established. The older caller could decide this with the missing input. Without it, preserve the affected evidence; see §§3 and 5(b).

Readers and boundaries: `v1.0.2:hermes_cli/auth_oauth_grants.py:550` · `v1.0.2:hermes_cli/auth_oauth_grants.py:790` · `v1.0.2:agent/credential_pool.py:2818` · `v1.0.2:hermes_cli/auth_oauth_grants.py:30`. `v0.23.6:hermes_cli/auth_oauth_grants.py:27-75` · `v1.0.2:hermes_cli/auth_oauth_grants.py:27-39` · `v1.0.2:hermes_cli/auth_oauth_grants.py:573-610` · `v1.0.2:hermes_cli/auth_oauth_grants.py:680-747`.

### A12 — Slash-only custom address

**INPUT-ERROR** · `credentials.md:284` · 0.23.2+. I custom endpoint text; R URL normalization. An all-slash value names no server.

Trailing slash removal leaves empty text, not a binding. Repetition never establishes origin and runtime may filter the row. No downstream migration requires a successful connection.

Readers and boundaries: `v1.0.2:agent/custom_entry_pool.py:62` · `v1.0.2:agent/custom_entry_pool.py:148`.

### A19 — Unrecoverable old MCP evidence

**NOTICE** · `credentials.md:316,332,498` · 1.0.1+. I client file and evidence sidecar; U former issuer. A malformed or ambiguous binding cannot authenticate a former association.

An existing malformed binding suppresses initial evidence; absent valid client or ambiguous sanitized basename cannot identify a grant. Discovery cannot prove a lost earlier association. No later pass should stamp or strip on guessed evidence.

Readers and boundaries: `v1.0.2:tools/mcp/auth/storage.py:482` · `v1.0.2:tools/mcp/auth/storage.py:500`. `v1.0.2:tools/mcp/auth/storage.py:482-519`.

### A26 — Extracted adapter grants

**NOTICE** · `credentials.md:482; P1140` · bundled through 0.23.5. I extracted adapter files; R extraction list; U successor reader. Installing a replacement is not evidence that it accepts a grant.

Core preserves artifacts and use probes, not a universal reader. Teams advertises continuity; actual external compatibility UNKNOWN. No general pool step consumes them. No automatic transfer of approval authority. The Meet, Teams pipeline, Feishu and Weixin trees are absent from 0.23.6.

Readers and boundaries: `v1.0.2:hermes_cli/left_core_migration/rows.py:176` · `v1.0.2:hermes_cli/left_core_migration/platform_use.py:105` · `v1.0.2:hermes_cli/profiles.py:177` · `v1.0.2:hermes_cli/left_core_migration/rows.py:287` · `v1.0.2:hermes_cli/left_core_migration/rows.py:311` · `v0.23.5:plugins/platforms/weixin/__init__.py:1` · `v0.23.5:plugins/platforms/feishu/__init__.py:1` · `v0.23.5:plugins/teams_pipeline/__init__.py:1` · `v0.23.5:plugins/google_meet/__init__.py:1`.

### A28 — WhatsApp client session

**NOTICE** · `credentials.md:483; P1137` · Z boundary. I session directory presence; U messaging client. The external client owns session interpretation.

Layout retains original client path, not a Hermes conversion or guarantee of external reader compatibility. No later credential step consumes session contents. External acceptance UNKNOWN.

Readers and boundaries: `v1.0.2:hermes_cli/home_data_layout.py:32` · `v1.0.2:hermes_cli/profiles.py:177`.

### A29 — Copilot JWT cache

**NOTICE** · `credentials.md:11,441` · F–0.22.5. I cache file; U provider refresh. Retirement did not promise a replacement cache.

Core cache reader leaves at 0.22.6; exclusion from exports is not a reader. No conversion requires a cached JWT; provider use can require new authorization.

Readers and boundaries: `v0.22.5:hermes_cli/copilot_auth.py:230` · `v1.0.2:hermes_cli/profiles.py:186`.

### D03 — Locked one-shot secret rewrite

**NOTICE** · `home-layout.md:336; credentials:440; P1136` · Z; same-path witness 0.20.6. U Desktop userData and keychain; R policy. A locked store can defeat even the real one-shot attempt.

Even on caught rewrite failure policy is marked migrated. An unreadable retained blob then reads unset; registry import can independently record completion without all tokens. No subsequent home migration repairs this.

Readers and boundaries: `v1.0.2:apps/desktop/electron/main.ts:7673` · `v1.0.2:apps/desktop/electron/main.ts:7690` · `v1.0.2:apps/desktop/electron/gateway-connections-store.ts:822` · `v2026.8.27:apps/desktop/electron/main.ts:8609`.

### H12 — Welcome machine grandfather

**PULL-IN** · `home-layout.md:338,325; credentials:134–135; P1150` · 0.22.0–0.22.4. I successful local claim and marker; R marker locations; M user home and platform. The release writes a plain Hermes marker after a successful grandfather, not a keychain credential.

Contrary to the old blanket exclusion, the marker is ordinary Hermes JSON. The missing launch case belongs to H13.

Readers and boundaries: `v0.22.4:hermes_cli/welcome_trial.py:132` · `v1.0.2:hermes_cli/anon_auth.py:632` · `v0.22.5:hermes_cli/welcome_trial.py:111` · `v1.0.2:hermes_cli/free_tier_bootstrap.py:234`. `v0.22.0:hermes_platform/resolver/known_dirs.py:36` · `v0.22.4:hermes_cli/install_state.py:109-112` · `v0.22.4:hermes_cli/install_state.py:149-161` · `v0.22.4:hermes_cli/welcome_trial.py:136-150`.

### H13 — Ambiguous local guest claim

**PARTIAL** · `home-layout.md:325; credentials:134–135; P1088` · 0.22.0–0.22.4. I local and shared auth plus messages; R guest criteria; U launch selection. Only a specific local Desktop owner can qualify.

Residual: Anonymous state lacks claim key, qualifying conversation and compatible shared state exist but possible local launch selections disagree. The older caller could decide this with the missing input. Without it, preserve the affected evidence; see §§3 and 5(b).

Readers and boundaries: `v0.22.0:hermes_cli/welcome_trial.py:132` · `v0.22.4:hermes_cli/welcome_trial.py:132` · `v1.0.2:hermes_cli/anon_auth.py:632` · `v1.0.2:hermes_cli/welcome_trial.py:142`. `v0.22.4:hermes_cli/anon_auth.py:202` · `v0.22.4:hermes_cli/anon_auth.py:995-1023` · `v0.22.4:hermes_cli/welcome_trial.py:136-165` · `v0.22.0:hermes_cli/auth_nous.py:435-498`.

### H30 — Interrupted welcome reservation

**PULL-IN** · `home-layout.md:325,338; credentials:134–135; P1150` · 0.22.0+. I reservation and guest records; R strict boolean; M user home and platform. Serve boot consumes a recorded reservation only for an already stamped guest.

No trial is awarded; finish the local marker transition only.

Readers and boundaries: `v0.22.4:hermes_cli/welcome_trial.py:115` · `v0.22.5:hermes_cli/welcome_trial.py:111` · `v1.0.2:hermes_cli/free_tier_bootstrap.py:234` · `v1.0.2:hermes_cli/welcome_trial.py:142` · `v0.22.0:hermes_cli/welcome_trial.py:115` · `v1.0.2:hermes_cli/welcome_trial.py:152`. `v0.22.0:hermes_cli/install_state.py:145-164` · `v0.22.0:hermes_platform/resolver/known_dirs.py:36` · `v1.0.2:hermes_cli/install_state.py:145-164` · `v1.0.2:hermes_cli/welcome_trial.py:142-156`.

### H05 — Current bundled and optional skills

**PULL-IN** · `home-layout.md:208–216,332; P1144` · F+. I installed packages and hub lock; R stock trees, hash and exclusion tables; M clock and path syntax. Stock fingerprints and optional provenance can be matched without running a skill.

Stock data here means the exact release inventory and inert bundled material, never running the skill or downloading updates.

Readers and boundaries: `v1.0.2:gateway/run_bootstrap.py:179` · `v1.0.2:hermes_cli/main.py:890` · `v1.0.2:hermes_cli/main_tui_launch.py:578` · `v1.0.2:tools/skills_sync.py:399` · `v1.0.2:tools/skills_sync_optional.py:193`. `v2026.8.3:tools/skills_sync.py:455-566` · `v2026.8.3:tools/skills_sync.py:675-950` · `v2026.8.19:tools/skills_sync.py:702-977` · `v2026.8.27:tools/skills_sync.py:711-1012` · `v2026.9.7:tools/skills_sync.py:363-418` · `v0.21.6:tools/skills_sync.py:396-459` · `v0.22.3:tools/skills_sync.py:396-459` · `v1.0.2:tools/skills_sync.py:190-202` · `v1.0.2:tools/skills_sync.py:399-460` · `v1.0.2:tools/skills_sync_optional.py:23-103` · `v1.0.2:tools/skills_sync_optional.py:193-233` · `v1.0.2:tools/skills_sync.py:228-395` · `v1.0.2:tools/skills_guard.py:1082`.

### H06 — Historical discontinued skill cleanup

**PULL-IN** · `home-layout.md:208–216,326,332; P1144` · F–0.21.5. I stock manifest, active and archived names; R target stock inventory. Use the historical list, not the final bundle.

Apply the conversion at its own gate; §3 gives the decision procedure and release limits.

Readers and boundaries: `v2026.9.24:tools/skills_sync.py:399` · `v0.21.6:tools/skills_sync.py:434` · `v1.0.2:tools/skills_sync.py:434`. `v2026.8.3:tools/skills_sync.py:918-935` · `v2026.9.7:tools/skills_sync.py:403-414` · `v1.0.2:tools/skills_sync.py:441-453`.

### H07 — Remote manifest opt-ins

**NOTICE** · `home-layout.md:222,333; P1145` · F–0.21.5. I local sync state; U remote manifest. A connected historical sync could have adopted subscriptions.

Remote adoption disappears at 0.21.6. Local skills-import-sync-state moves local structure only; neither state file is a remote opt-in or used by Z to restore it.

Readers and boundaries: `v2026.9.24:tools/skills_sync_client.py:195` · `v2026.9.24:tools/skills_sync_client.py:440` · `v1.0.2:tools/skills_sync.py:399`.

### H09 — Blank Relay selector

**NOTICE** · `home-layout.md:185,334; P1146` · 0.21.4+. I legacy exporter lines and selector; R key matching. The real writer also treats an existing blank assignment as defined.

A blank existing assignment can pass eligibility yet suppress selector insertion. Once legacy lines are commented a second migration sees no active input. No step consumes the intended export.

Readers and boundaries: `v1.0.2:hermes_cli/relay_plugin_migrate.py:164` · `v1.0.2:hermes_cli/relay_plugin_migrate.py:192`. `v1.0.2:hermes_cli/relay_plugin_migrate.py:168-196` · `v1.0.2:hermes_cli/subcommands/migrate.py:31-42`.

### H14 — Malformed setup profile

**INPUT-ERROR** · `home-layout.md:270,323` · 0.21.5 only. I profile.yaml and roster; R role. The historical role writer recreates malformed metadata.

If unreadable, cannot safely add role. Name stops proving guide identity at 0.21.6; subsequent setup-latch-returning-user checks new identity, not this role. Z has no name-adoption job.

Readers and boundaries: `v2026.9.24:hermes_cli/setup_profile.py:52` · `v0.21.6:hermes_cli/setup_profile.py:153` · `v1.0.2:hermes_cli/onboarding_run.py:83`. `v2026.9.24:hermes_cli/setup_profile.py:62-77` · `v2026.9.24:hermes_cli/profiles.py:575-584` · `v2026.9.24:hermes_cli/profiles.py:854-889`.

### H15 — Returning user latch

**PARTIAL** · `home-layout.md:274,324; P1099` · 0.21.6–0.21.7. I guide marker, profile roster and sessions; U Desktop launch. Evidence of past use is not a choice of launch profile.

Residual: Returning-user check positive with no guide and unset intro, but possible launch profiles would write different files. The older caller could decide this with the missing input. Without it, preserve the affected evidence; see §§3 and 5(b).

Readers and boundaries: `v0.21.7:hermes_cli/setup_profile.py:153` · `v1.0.2:hermes_cli/onboarding_run.py:83` · `v0.21.6:hermes_cli/setup_profile.py:153`. `v0.21.6:agent/onboarding.py:226-253`.

### H29 — Meet active pointer

**NOTICE** · `home-layout.md:352` · F–0.23.5. I meeting pointer; U active client. A stopped process cannot transfer a meeting.

Old process pointer cannot continue a stopped meeting. External successor compatibility UNKNOWN; no step needs the PID and no new process is inferred. The bundled Meet tree ends at 0.23.5; 0.23.6 has no such core reader.

Readers and boundaries: `v0.22.0:plugins/google_meet/process_manager.py:22` · `v1.0.2:hermes_cli/left_core_migration/rows.py:176` · `v1.0.2:hermes_cli/left_core_migration/rows.py:166` · `v0.23.5:plugins/google_meet/__init__.py:1` · `v0.23.5:plugins/google_meet/process_manager.py:22`.

### D06 — Rejected journal aggregate

**NOTICE** · `home-layout.md:336; P1148` · Z; same-path witness 0.20.2. U client journal; R limits and validation. The client itself drops invalid or excess snapshots.

Client claims migration and removes aggregate before size, JSON, version and snapshot checks. Invalid, too large, expired or excess entries need not survive. No backend step consumes unsaved drafts.

Readers and boundaries: `v1.0.2:apps/desktop/src/lib/inflight-turn-journal.ts:554` · `v1.0.2:apps/desktop/src/lib/inflight-turn-journal.ts:568` · `v2026.8.16:apps/desktop/src/lib/inflight-turn-journal.ts:21`.

### J06 — Drift guard alert

**NOTICE** · `cron.md:407` · 0.20.1–0.21.1 dedup. I drift flag; R retired guard; U live alert. The old flag never guaranteed an alert or later cleanup.

0.21.2 retires guard behavior, not a bulk flag cleanup. A residual clear helper is not the former alert path. Retained drift_alerted is inert, independent of preflight_alerted and all job repairs.

Readers and boundaries: `v2026.9.7:cron/jobs.py:2112` · `v2026.9.11:cron/jobs.py:3222` · `v1.0.2:cron/jobs.py:508` · `v2026.8.3:cron/scheduler.py:3390`.

### J07 — Creation route and resnapshot

**NOTICE** · `cron.md:408; P1151` · snapshot routing 0.21.2–0.21.3. I job snapshot; R routing rules; U user pin. A real upgrade also retires automatic snapshot routing.

0.21.4 removes snapshot routing and resnapshot. Unpinned jobs now follow live defaults even if old fields survive a save. No conversion requires a pin.

Readers and boundaries: `v2026.9.14:cron/jobs.py:2042` · `v2026.9.21:cron/scheduler.py:1561` · `v1.0.2:cron/jobs.py:2010` · `v1.0.2:cron/scheduler.py:1674` · `v2026.9.14:cron/scheduler.py:1356`.

### J09 — Uncertain claimed delivery

**NOTICE** · `cron.md:180–181,410; P1152` · Z; same-path witness 0.22.1. I claimed mail; U delivery acknowledgement. Retry could duplicate an actual send.

Claimed is not definitely unsent. Recovery cannot guarantee delivery or safely repeat. Execution status is not proof by itself; no migration may replay it.

Readers and boundaries: `v1.0.2:cron/bot_chat_legacy.py:138` · `v1.0.2:cron/delivery_outcome.py:260` · `v1.0.2:cron/bot_chat_legacy.py:49` · `v0.22.1:cron/bot_chat_legacy.py:4`.

### J10 — Missing or shifted next slot

**PULL-IN** · `cron.md:250–269,287,304,411; P1153` · F+. I jobs and occurrence rows; R schedule semantics; M clock and zone. The due scan uses conversion time, not the original creation zone.

Apply the conversion at its own gate; §3 gives the decision procedure and release limits.

Readers and boundaries: `v1.0.2:cron/jobs.py:2955` · `v1.0.2:cron/jobs.py:3012` · `v1.0.2:cron/jobs.py:3076` · `v1.0.2:cron/jobs.py:1198`. `v1.0.2:hermes_time.py:87-127` · `v1.0.2:hermes_time.py:150-170` · `v1.0.2:cron/jobs.py:2871` · `v1.0.2:cron/jobs.py:3272`.

### J11 — Historical reanchor window

**PARTIAL** · `cron.md:250,285–287,304,411; P1153` · earlier than 0.22.6. I raw timestamps and pins; R older guards; M now; U past clock or override. Apply the historical guard now; do not simulate elapsed ticks.

Residual: Surviving enabled off-zone cron row with evidence of a former mismatch, unresolved original zone or missed guarded slot, and no completion/manual/hold explanation. The older caller could decide this with the missing input. Without it, preserve the affected evidence; see §§3 and 5(b).

Readers and boundaries: `v0.22.6:cron/jobs.py:3009` · `v1.0.2:cron/jobs.py:3012` · `v1.0.2:cron/jobs.py:3076` · `v0.22.5:cron/jobs.py:2996`. `v2026.8.3:cron/jobs.py:2356-2400` · `v2026.8.27:cron/jobs.py:3646-3679` · `v2026.9.7:cron/jobs.py:2932-2960` · `v1.0.2:hermes_time.py:87-127` · `v1.0.2:hermes_time.py:167-170`.

### J14 — Malformed jobs document

**INPUT-ERROR** · `cron.md:252,411; P1153` · F+. I jobs bytes; R tolerant parser. Some malformed containers have an explicit automatic repair.

Retrying a parse cannot restore broken bytes. jobs-honor-pause, slot and Desktop saves cannot serialize a replacement list from a failed read; malformed isolated expressions are skipped, not a reason to drop siblings.

Readers and boundaries: `v1.0.2:cron/jobs.py:508` · `v1.0.2:cron/jobs.py:2915` · `v1.0.2:cron/jobs.py:2955` · `v1.0.2:cron/jobs.py:1386`. `v1.0.2:cron/jobs.py:1374-1473`.

### J16 — Missed write-back with unavailable evidence

**NOTICE** · `cron.md:177–181,410; R54` · 1.0.0+. I terminal mail, ledger and latest job; U lost outcome. The old transition is not rerun by boot.

If disposition already landed, next drain ignores nonqueued records. _terminal may find no usable receipt or the correct redaction may be unavailable. A later real writer might settle but no boot sweep is guaranteed. jobs-scan accepts stale status. An independently proven later result can still be recorded by its owner. No unconditional backfill exists.

Readers and boundaries: `v1.0.2:cron/bot_chat_legacy.py:49` · `v1.0.2:cron/delivery_outcome.py:60` · `v1.0.2:cron/delivery_outcome.py:278`.

### J17 — Unorderable mail

**INPUT-ERROR** · `cron.md:179–181; P1152` · 0.21.4+. I pending records; R ordering key. Sorting can fail before per-record handling.

Sorting mixed sequence types fails before per-item isolation. An unreadable object is skipped, not terminal proof. cron-mail-disposition and J15 cannot safely reconstruct queue order or parked identity.

Readers and boundaries: `v1.0.2:cron/bot_chat_legacy.py:37` · `v1.0.2:cron/bot_chat_legacy.py:54` · `v1.0.2:cron/bot_chat_legacy.py:147`.

### G04 — Opaque routing scope and cold path

**PARTIAL** · `gateway.md:110–119,149,551; P1094,1097,1455` · F+. I directories, routing DB and JSON; R cold paths; M actual paths; U process-only scope. Use the real namespace; old path aliases do not prove a launch.

Residual: Two viable cold paths or scope selections give different output for overlapping mirror and DB entries with no persisted discriminator. The older caller could decide this with the missing input. Without it, preserve the affected evidence; see §§3 and 5(b).

Readers and boundaries: `v1.0.2:gateway/session_persistence.py:392` · `v1.0.2:gateway/session_persistence.py:649` · `v1.0.2:gateway/session_persistence.py:752` · `v1.0.2:gateway/session_persistence.py:1038`. `v2026.8.3:gateway/session.py:1284-1393` · `v1.0.2:gateway/session_persistence.py:429` · `v1.0.2:gateway/session_persistence.py:649-655` · `v1.0.2:gateway/session_persistence.py:821-864`.

### G09 — Unresolved handoff lane

**PARTIAL** · `gateway.md:424–430,445–449,551; R306–309,323–327` · 0.22.6+. I lineage and platform; R builtin lane tables; U plugin registration. Run the historical builtin test before a platform leaves core.

Residual: Otherwise valid handed-off local receipt targeting a plugin-only source with unresolved registration. The older caller could decide this with the missing input. Without it, preserve the affected evidence; see §§3 and 5(b).

Readers and boundaries: `v1.0.2:gateway/session_authority.py:1887` · `v1.0.2:gateway/session_local_recovery.py:521` · `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:45` · `v1.0.2:gateway/session_bot.py:276`. `v0.22.6:gateway/session_local_recovery.py:427-445` · `v0.23.1:gateway/config.py:217-268` · `v0.23.3:gateway/session_local_recovery.py:441-463` · `v0.23.6:gateway/config.py:223-307` · `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:14-106`.

### G11 — Failed room import

**INPUT-ERROR** · `gateway.md:270–272; P1124` · 0.21.4+. I source stores and receipt; R import savepoint. Absence is not a failed open.

Standalone opener checks source receipt, including explicit zero. Savepoint failure must not look like missing source. rooms-handoff-standalone and rooms-policy-replay can otherwise omit entire missing rooms or fence incomplete copies.

Readers and boundaries: `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:41` · `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:119` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:89`. `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:35-147` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:89-121`.

### G12 — Standalone handoff

**PULL-IN** · `gateway.md:283–286,551; P1098,1124` · 0.22.6+. I identity, source fences and destination; M OS subject and clock; R authority naming. The owner comes from the current OS, not a live login.

Apply the conversion at its own gate; §3 gives the decision procedure and release limits.

Readers and boundaries: `v1.0.2:gateway/hosted_rooms_gateway_import.py:89` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:127` · `v1.0.2:gateway/session_hosted_service.py:326`. `v0.22.6:gateway/hosted_rooms_gateway_import.py:49-154` · `v0.22.6:gateway/session_worker_reservation.py:54-60` · `v1.0.2:gateway/owner_identity.py:17-20` · `v1.0.2:gateway/session_worker_reservation.py:54-60` · `v1.0.2:gateway/hosted_rooms.py:158-164` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:66-121` · `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:472-534`.

### G13 — Lost installation identity

**INPUT-ERROR** · `gateway.md:286,551; P1098` · 0.22.6+. I former authority and identity file; M UUID; U lost identity. Generating an ID cannot prove ownership of preexisting rooms.

Newly minted install ID need not match old local authority or handoff fence. Startup cannot infer ownership; standalone history may stay outside canonical gateway. Replay of actual stores does not transfer it.

Readers and boundaries: `v1.0.2:hermes_cli/install_identity.py:55` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:108`. `v1.0.2:hermes_cli/install_identity.py:50-84` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:66-79`.

### G15 — Room replay gap

**INPUT-ERROR** · `gateway.md:344` · 0.21.0+. I event log and cursor; R bounded replay. A stalled page cannot supply missing events.

Z resumes v5 with lagging cursor, but nonadvancing pages or cursor beyond tip cannot prove full history. Later rooms-policy-replay may skip events on a false cursor. No new durable events offline.

Readers and boundaries: `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:431` · `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:472`. `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:431-472`.

### H22 — Installation identity and hash salt

**PULL-IN** · `home-layout.md:342; R35,49,59` · Z; same-path witness 0.21.1. I physical root identity; R validator; M platform and random UUID. Publish a stable identity on actual first demand, not a guessed former ID.

Only an actual identity demand is in scope. Log salt creation on a later log event is not a second startup conversion.

Readers and boundaries: `v1.0.2:hermes_cli/install_identity.py:55` · `v1.0.2:gateway/platforms/helpers.py:502` · `v2026.9.7:hermes_cli/install_identity.py:66` · `v1.0.2:hermes_cli/install_identity.py:61`. `v2026.8.31:gateway/hosted_rooms.py:282` · `v2026.8.31:hermes_cli/install_identity.py:74-126` · `v2026.9.7:hermes_cli/install_identity.py:66-108` · `v2026.9.14:hermes_cli/install_identity.py:50-84` · `v2026.9.21:hermes_cli/install_identity.py:50-85` · `v0.21.6:hermes_cli/install_identity.py:50-86` · `v1.0.2:hermes_cli/install_identity.py:13-84` · `v1.0.2:gateway/hosted_rooms.py:158-164` · `v1.0.2:gateway/platforms/helpers.py:502-536`.

### K01 — Board damage

**INPUT-ERROR** · `kanban.md:234,135` · F+. I board file, WAL, schema; R rebuild list. Administrative salvage is not unconditional startup.

Connect can check header, recover WAL or offer salvage. No general conversion of a corrupt sibling. Undeclared objects removed by a stock rebuild are not damage and are not reported. K11 and K12 are declared deviations, not extra input problems.

Readers and boundaries: `v1.0.2:hermes_cli/kanban_db_connect.py:121` · `v1.0.2:hermes_cli/kanban_db_connect.py:510` · `v1.0.2:hermes_cli/kanban_db_connect.py:1094`. `v1.0.2:hermes_cli/kanban_db_connect.py:461` · `v1.0.2:hermes_cli/kanban_db_connect.py:572` · `v1.0.2:hermes_cli/kanban_db_connect.py:654-686` · `v1.0.2:hermes_cli/kanban_db_connect.py:737` · `v1.0.2:hermes_cli/kanban_db_connect.py:1175`.

### K06 — Naive parked deadline

**PULL-IN** · `kanban.md:88–90,243; P1156` · 1.0.0+. I task and latest event; R marker grammar; M configured or local zone. Use server time zone at first ADD, not the zone at park time.

Apply the conversion at its own gate; §3 gives the decision procedure and release limits.

Readers and boundaries: `v1.0.2:hermes_cli/kanban_db_connect.py:1156` · `v1.0.2:hermes_cli/kanban_db_schedule.py:107` · `v1.0.2:hermes_cli/kanban_db_schedule.py:129` · `v1.0.2:hermes_cli/kanban_db_connect.py:1165`. `v1.0.0:hermes_cli/kanban_db_schedule.py:15-126` · `v1.0.2:hermes_cli/kanban_db_connect.py:1156-1172` · `v1.0.2:hermes_time.py:87-155`.

### K10 — External board pin

**NOTICE**, 0.20.1–1.0.2. The target startup resolver can follow the pin, but the tool does not open or modify that external board. Require an effective persisted pin resolving outside the physical installation; do not infer one from a transient override or read the external database. See `v2026.8.13:hermes_cli/kanban_db.py:713–730` and `v1.0.2:hermes_cli/kanban_db.py:541–567`.

### S01 — Ambiguous Kanban worker source

**NOTICE** · [state-backfills §3](state-backfills.md#sessions-kanban-worker-source) · through 0.22.2, plus surviving candidates. A real default spawn chooses the dispatcher home and prefix; board/PID/run/workspace history does not prove that call. No offline retag or new receipt. Preserve unresolved candidate source and dependent refusal progress. The older live branch and the scoped read-only predicate are distinct; see §§3 and 5(b).

Readers and boundaries: `v0.22.2:hermes_cli/kanban_db_dispatch.py:2923` · `v0.22.1:hermes_cli/kanban_db_dispatch.py:2720` · `v1.0.2:hermes_cli/kanban_db_dispatch.py:2445` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:39` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:54` · `v1.0.2:persistence/sqlite/conversation/_store/compression.py:126`. `v2026.8.3:hermes_state.py:8433-8466` · `v0.21.6:hermes_state.py:1650-1671` · `v0.22.2:hermes_cli/kanban_db.py:596-599` · `v0.22.2:hermes_cli/kanban_db_dispatch.py:2715-2735`.

### S04 — Now-rejected stranded IDs

**NOTICE** · `state-backfills.md:158–165,298` · before 0.22.3 or 1.0.1. I source IDs and retirement set; R import constraints; U user selection. An older permissive optional importer did not imply a requested import.

New importer refuses retired IDs or control characters even on request. Older acceptance is not permission to bypass validation. No later pass requires prohibited IDs in a new home.

Readers and boundaries: `v0.22.3:hermes_state_portability.py:681` · `v1.0.1:persistence/sqlite/housekeeping/_portability.py:310` · `v1.0.2:persistence/sqlite/housekeeping/_portability.py:310`.

### S06 — Former compression edge

**NOTICE** · `state-backfills.md:110–115,159; gateway:472; kanban:178` · through 0.23.5. I parent and worker child, adoption marker; R compression boundary; U adoption intent. A changed traversal rule does not itself persist a join.

0.23.6 excludes unadopted worker-created child under nonworker chat. Old unresolved receipt, stray notification or stranded segment may no longer follow that path. Current import, reclaim and local adoption must honor the new boundary; do not forge _chat_adopted.

Readers and boundaries: `v0.23.5:persistence/sqlite/conversation/_store/compression.py:28` · `v0.23.6:persistence/sqlite/conversation/_store/compression.py:28` · `v1.0.2:persistence/sqlite/conversation/_store/compression.py:28`.

### S07 — Invalid UID cursor

**INPUT-ERROR** · `state-backfills.md:46–55,223–224; P1111–1112` · 0.21.6+. I cursor and done key; R integer parser. A corrupt cursor is not zero.

Text MAX problem ends at 0.22.3 via rowid, but malformed int cursor still raises before state-rung-30 and state-version-advance. Done row of any value suppresses scan. messages-display-slots can miss UID-based folds if progress is falsely invented.

Readers and boundaries: `v0.22.3:hermes_state_schema.py:1139` · `v1.0.2:persistence/sqlite/_schema.py:1316` · `v1.0.2:persistence/sqlite/_schema.py:1364` · `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1226`. `v1.0.2:persistence/sqlite/_schema.py:1351`.

### S09 — Nonunique message IDs

**INPUT-ERROR** · `state-backfills.md:86,223–224,312` · 0.21.2+. I message IDs; R by-ID SQL. Ambiguous IDs can modify another session.

Display UPDATE by id can hit another session. Refusal integer conversion can also bind wrong rows. Read-only legacy projection does not prove a safe writer. Do not let either repair cross session boundaries.

Readers and boundaries: `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1258` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:160` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_display.py:12`.

### S10 — Unpageable display holes

**INPUT-ERROR** · `state-backfills.md:223–224` · 0.21.4+. I display holes; R positive cursor. Earlier full scan could reach these IDs; S22 is the separate notice.

Reconciliation starts at zero and walks increasing IDs. Nonpositive rows can never be reached despite missing predicate. Legacy read projection can still display history; no other conversion requires a synthetic slot.

Readers and boundaries: `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1213` · `v1.0.2:persistence/sqlite/conversation/_store/legacy_display.py:12`.

### S11 — Unwritable lineage JSON

**INPUT-ERROR** · `state-backfills.md:128–129; state-schema:132,145,156; P1094,1103` · 0.20.1+; numbered 0.23.1+. I model_config and edges; R JSON guards. Unreadable metadata cannot safely receive lineage flags.

Use tagged guarded lookups and exact setter. Report store and row ID only. A row skipped by the tag is unchanged; independent work and the normally eligible stamp continue. A tagged failed reopen still fails.

Readers and boundaries: `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:506` · `v1.0.2:persistence/sqlite/_schema.py:1264` · `v1.0.2:persistence/sqlite/_schema.py:1312` · `v1.0.2:persistence/sqlite/conversation/_store/compression.py:28` · `v1.0.2:persistence/sqlite/_schema.py:1220`.

### Q01 — Damaged main store and historical snapshot

**INPUT-ERROR** · `state-schema.md:300,304; R30,36,48,55,357` · through 0.23.5 broader restore. I database family and snapshots; R repair gates; U unrecorded epoch. Restore authority changed across releases.

Writable holder can attempt guarded repair, not guaranteed. At 0.23.6 update restore narrows from historical fallback to same-run proof; no update tail runs here. state-declared-schema, state-version-advance and all row repairs need an intact store.

Readers and boundaries: `v0.23.5:hermes_cli/update_cmd_maint.py:420` · `v0.23.6:hermes_cli/update_cmd_maint.py:620` · `v1.0.2:hermes_cli/update_cmd_maint.py:620` · `v1.0.2:persistence/sqlite/_holder.py:450`. `v0.23.5:hermes_cli/update_cmd_maint.py:397-458` · `v0.23.6:hermes_cli/update_cmd_maint.py:482-659` · `v1.0.2:persistence/sqlite/_holder.py:426-477`.

### F04 — Damaged index or orphan shadows

**INPUT-ERROR** · `state-fts.md:215,223; R31,37,51,56,63` · F+. I index definitions and shadows; R fail-open and rebuild paths. Fail-open is not permission to erase unknown tables.

Z knows inline and modern detach, stale rebuild and doctor paths. Real structural damage or orphan names can block fts-reconcile-search-schema, state-rung-30 and safe stamping. Missing optional native tokenizer alone is not corruption.

Readers and boundaries: `v1.0.2:persistence/sqlite/_schema.py:573` · `v1.0.2:persistence/sqlite/_schema.py:1692` · `v1.0.2:persistence/sqlite/_schema_ddl.py:1147` · `v1.0.2:persistence/sqlite/_state/repair.py:1160`. `v1.0.2:persistence/sqlite/_schema.py:652-669` · `v1.0.2:persistence/sqlite/_schema.py:728`.

### F05 — Native bigram rebuild

**NOTICE** · `state-fts.md:105–107,162,216; P1157` · F–0.23.0. I historical CJK tables; R tokenizer policy; U native extension. The final release retires this index even after an earlier successful build.

A capable ordinary open with a viable claim ensures marker-gated C triggers, but does not drain the cursor. A still-present family with `fts_cjk_stale` remains detached; `hermes sessions optimize-storage` performs native reset/reseed or claim completion on a capable supported release. 0.23.1 retires C without loading its tokenizer, so clean retirement leaves no outstanding C rebuild.

Readers and boundaries: `v0.23.0:hermes_state_fts.py:102` · `v0.23.1:hermes_state_fts.py:165` · `v1.0.2:persistence/sqlite/_schema.py:1779`. `v0.23.0:hermes_state_fts.py:102` · `v0.23.1:hermes_state_fts.py:165` · `v1.0.2:persistence/sqlite/_schema.py:1779`.

### F06 — Unfinishable search cursor or trash collision

**INPUT-ERROR** · `state-fts.md:45–46,157,223; P1456` · F+. I progress and trash objects; R maintenance guards. Existing unrelated names cannot be reused.

Explicit optimizer can recognize interrupted work, but malformed progress or collision cannot be assumed recoverable. fts-finish-rebuild can stall and fts-align-word-source can erase old claim; fts-retire-cjk cannot rename over unrelated trash safely.

Readers and boundaries: `v1.0.2:persistence/sqlite/admin/_maintenance.py:180` · `v1.0.2:persistence/sqlite/_schema.py:1779` · `v1.0.2:persistence/sqlite/_schema.py:392`.

### O09 — Pre-SQLite Matrix pickle

**NOTICE** · `other-stores.md:247; P1158` · Z; same-path witness 0.20.0. I legacy pickle presence; U client device keys. The adapter deletes rather than imports the old format.

crypto_store.pickle is unlinked, not imported into SQLite. A valid new database is not proof of recovered old keys. No core pass consumes the pickle.

Readers and boundaries: `v1.0.2:plugins/platforms/matrix/adapter.py:1032` · `v2026.8.3:plugins/platforms/matrix/adapter.py:1779` · `v1.0.2:plugins/platforms/matrix/adapter.py:1040`.

### O10 — Holographic shards and vectors

**NOTICE** · `other-stores.md:133–140,248; P1159` · F–0.21.6. I shard files; U provider and embedding model. Schema migration is not vector generation.

Known local DDL already belongs to holographic-schema. Bundled opener disappears 0.21.7. Unknown paths or plugin shard formats cannot be repaired by core; vector generation not implied. No later core consumer.

Readers and boundaries: `v0.21.6:plugins/memory/holographic/store.py:126` · `v1.0.2:plugin-catalog/holographic.yaml:1`.

### O11 — RetainDB replay

**NOTICE** · `other-stores.md:143–149,249; P1160` · F–0.23.5. I pending rows; R oldest-first cap; U provider and network. The old provider could enqueue pending messages before extraction.

Old opener selects oldest 200 by ID for enqueue. Removed 0.23.6. Queue schema needs no replay; Z installer is not a consumer or acknowledgement.

Readers and boundaries: `v0.23.5:plugins/memory/retaindb/__init__.py:197` · `v1.0.2:hermes_cli/memory_provider_migration.py:46`.

### O12 — Honcho pin and clone

**NOTICE** · `other-stores.md:250; P1161` · F–0.21.5. I legacy pin; U interactive choice. Setup writes on confirmation, not mere update.

Interactive alias pinPeerName yielded to pinUserPeer and clone inherited default. No unconditional file write. 0.21.6 removes wizard; no later core reader. Do not rewrite an unselected block.

Readers and boundaries: `v2026.9.24:plugins/memory/honcho/cli.py:293` · `v2026.9.24:plugins/memory/honcho/cli.py:819` · `v1.0.2:plugin-catalog/honcho.yaml:1`.

### O13 — Honcho prior history

**NOTICE** · `other-stores.md:251; P1162` · F–0.21.0. I prior history; U remote owner and API. An authorized older session could transfer local history.

migrate_local_history disappears at 0.21.1. prior_history.txt is not migrated by memory installer or consumed by any later core pass.

Readers and boundaries: `v2026.8.31:plugins/memory/honcho/session.py:1051` · `v1.0.2:plugin-catalog/honcho.yaml:1`.

### O14 — Honcho memory files

**NOTICE** · `other-stores.md:251; P1162` · F–0.21.5. I memory files and peer mapping; R routing; U cloud access. A previously authorized peer could receive files at session startup.

0.20.1 restricts transfer to known owner; MEMORY and USER go to user, SOUL to AI. Bundled upload disappears at 0.21.6. Files survive; config-rung-41 can edit SOUL independently, not evidence of upload.

Readers and boundaries: `v2026.8.13:plugins/memory/honcho/session.py:1124` · `v2026.9.24:plugins/memory/honcho/session_migration.py:13` · `v1.0.2:plugin-catalog/honcho.yaml:1`.

### O15 — Hindsight config fallback

**NOTICE** · `other-stores.md:252; P1163` · F–0.21.4. I legacy config; R fallback order; U successor. The old reader did not write the fallback into a home.

Earlier profile then global then environment fallback narrows to nonempty mapping and disappears in core at 0.21.5. No implicit copy and no downstream home dependency.

Readers and boundaries: `v2026.9.21:plugins/memory/hindsight/__init__.py:258` · `v1.0.2:plugin-catalog/hindsight.yaml:1`.

### O16 — Opaque plugin and SDK databases

**NOTICE** · `other-stores.md:253; P1164` · Z boundary. I plugin-owned store; U SDK and schema. Core storage paths do not define plugin migrations.

Core offers path access, not caller DDL or a reader guarantee. Oldest shape UNKNOWN. No core step uses their contents; no automatic conversion can be credited.

Readers and boundaries: `v1.0.2:plugins/plugin_storage.py:27`.

## 3. Routine entries

These are amendments to the named routines, not second invocations. Shared entries are printed once. Later references to the same entry use its full algorithm and cells below. The base algorithm, SQL, fixtures, and pair-spec absorption are incorporated below from each owning catalogue §3; **the decision and numbered amendment take precedence** over old deferrals, in particular prohibitions based on a hypothetical copied installation. The area’s shared writer and §4 ordering remain in force. Inputs, tagged provenance and edge cases in §2 and the residual predicates in §5 are part of each entry.

**Cells.** In order, one per TO; `-` is blank. The value is the first release of the implementation, not evidence that the gate fired. Every row uses these targets:

`0.20.1 0.20.2 0.20.3 0.20.4 0.20.5 0.20.6 0.21.0 0.21.1 0.21.2 0.21.3 0.21.4 0.21.5 0.21.6 0.21.7 0.22.0 0.22.2 0.22.1 0.22.3 0.22.4 0.22.5 0.22.6 0.22.7 0.23.0 0.23.1 0.23.2 0.23.3 0.23.4 0.23.5 0.23.6 1.0.0 1.0.1 1.0.2`

Dated source aliases: 0.20.0=v2026.8.3, 0.20.1=v2026.8.13, 0.20.2=v2026.8.16, 0.20.3=v2026.8.16.2, 0.20.4=v2026.8.18, 0.20.5=v2026.8.19, 0.20.6=v2026.8.27, 0.21.0=v2026.8.31, 0.21.1=v2026.9.7, 0.21.2=v2026.9.11, 0.21.3=v2026.9.14, 0.21.4=v2026.9.21, 0.21.5=v2026.9.24. Later tags are v followed by the release. In source excerpts F/floor and Z denote the first and last tags. Config C/M/B/V/U = hermes_cli/{config,config_migrations,config_backups,config_version_stamp,update_cmd_config}.py; credentials G/A = hermes_cli/{auth_oauth_grants,auth}.py; cron J = cron/jobs.py. A file alias always takes the cited target, not the current checkout.

**Contract for every card.** Pass scope is each physical owning home unless marked root, board or cross-home. Probe against the original physical identity and current staged contents. Apply the per-datum later-era veto first. `needed` is the specified gate plus a genuine outstanding write (including a receipt, first ADD or a triggered creation); no dirtiness from the comparison itself. Completion is the indicated file/column/row or receipt, never an invented success bit. No release-detection marker from an ordinary value, random ID, time or negative result. Skip already complete shapes. No service locks, live leases, subprocesses, plugin dispatch or network; retain tagged savepoint, conflict and retry semantics inside one journaled pair. Missing required proof never becomes an empty source. Roll back indivisible failures before later consumers. Time and UUID are parameters; compare shape, relationships and stable reread, not historical bytes. All other results are deterministic for the named inputs.

**Config shared writer.** Per home config.yaml, original raw stamp for the whole traversal, target-specific first-stamp list and supported floor; do not lower or reopen an existing stamp. Only execute eligible transformations. On old versions use the actual intermediate saves, on 1.0.1+ one staged document and queued effects. The normal completion marker is the eligible final stamp plus the emitted shape, not absence of a key alone. Respect separate first-save hooks. See `v2026.9.24:hermes_cli/config_migrations.py:759`, `v1.0.2:hermes_cli/config_migrations.py:1103-1147`, `v1.0.2:hermes_cli/config.py:1181-1205`, `v1.0.2:hermes_cli/config_version_stamp.py:90`. Absorbs the owning config §3 pair-spec crosswalk for the exact rungs, including aliases.

**Time contract.** Read the persisted scoped HERMES_TIMEZONE where allowed, not another served home’s environment, then the effective timezone string, then the system-local fallback. Use target ZoneInfo and datetime conversion, preserving target handling of invalid zones, folds, gaps and offsets. Capture one aware scan time, not one per job. A parseable offset is not evidence of a past configured zone. Use actual local rules at conversion, never host data of a different staging computer. `v1.0.2:hermes_time.py:87-170`. For jobs keep the same raw and normalized record; enabled and pause authority before time repairs, completed/error and exact manual/completed-occurrence exceptions per variant; first matching raw ID for writeback. Save changed jobs only as the target jobs writer, preserving unrelated rows, with updated_at from its clock. No simulated execution. `v1.0.2:cron/jobs.py:2871-2955`, `v1.0.2:cron/jobs.py:3272`.

**Machine marker writer.** Treat this as a Hermes-owned installation marker, not generic permission to modify OS state. Register the real external destination in the overlay and rollback manifest under DESIGN §5; if not supportable, stop before the coupled claim. Copy `v0.22.0:hermes_platform/resolver/known_dirs.py:36-45` and target expansion order: Windows LOCALAPPDATA/Nous Research/.machine plus read-only MSIX matches, macOS user Library/Application Support/Nous Research/.machine, otherwise available XDG_STATE_HOME/nous-research/.machine then user .local/state/nous-research/.machine. Read all resolved candidates; create parents and atomic_json_write only the first if any. Strip process cache invalidation. Do not query a credential store. The primary empty JSON object is the completed output, not proof of a historical grant. `v0.22.4:hermes_cli/install_state.py:109-112`, `v1.0.2:hermes_cli/install_state.py:145-164`.

**Verification basis.** Static `git show TAG:PATH` at the §2 lines and variant sources, `git grep -n SYMBOL TAG -- PATH`, and data-order membership comparison. For copied stock, retain a build-time table per tag with original relative path, source blob identity, target-specific hash and provenance. Do not consult git on the user’s computer. The cases below are fixture specifications, not claims of sandbox execution. New amendments also absorb the corresponding §2 audit locator; no invented pair-spec line for newly detected work.

### C12 — `config-rung-12`

**Owner:** config.md · **Pass and position:** config-migration after #11, before #13. **Sources:** §2 C12.

1. On due raw config.yaml with list candidates use TO field forwarding, not effective credentials. Translate literal unresolved URL expressions when the normalizer accepts them; do not evaluate key_cmd. Separate output from authentication: defer binding and pruning for a managed endpoint with no proven effective owner. Test duplicate names and an invalid first URL with valid second alias; retain first provider, use fallback only where supported.

`config-rung-12` cells: `0.20.0 0.20.2 0.20.2 0.20.2 0.20.5 0.20.5 0.20.5 0.20.5 0.21.2 0.21.2 0.21.4 0.21.4 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6`

Before 0.20.0–1.0.2; below floor for stamped input, **still relevant to unstamped**. Nonempty `custom_providers` list → `providers` map. Iterate dictionaries with URL, slugify string name (lower, spaces to hyphens, remove parentheses, collapse repeats, trim hyphens), else hostname dots→hyphens or `endpoint`; on collisions suffix starting at migrated count, never overwrite. Target converter determines copied fields, transport aliases, placeholder API key removal; drop entire old list only if ≥1 translated; mixed invalid entries then disappear. `v2026.8.3:M:76–143`; `Z:M:192–246`. Variants include transport canonicalization at 0.20.2 (`0.20.1__0.20.2.files.md:L50`); retained fields at 0.20.5, 0.21.2, 0.21.4 (non-string name fallback; `catalog_provider`, `session_affinity_header`), use TO's `_custom_provider_entry_to_provider_config` not an allowlist from the last release. `0.20.4__0.20.5.md:L59`; `0.21.1__0.21.2.md:L114`; `0.21.3__0.21.4.files.md:L41`. Not a sweep of already-modern providers.

|First|Last|Persisted provider-entry variant (in addition to common writer)|
|---|---|---|
|0.20.0|0.20.1|After normalization emit `api` from first usable base_url/url/api. Forward present normalized `name,api_key,key_env,models,context_length,rate_limit_delay,discover_models,extra_body,extra_headers,ssl_ca_cert,ssl_verify`; `model`→`default_model`, `api_mode`→`transport`. List model ids → map of trimmed ids to `{}`; dict list members use id then name and preserve other members as metadata. Do not copy unknown raw fields. `v2026.8.3:C:1284–1513`.|
|0.20.2|0.20.4|Canonicalize known aliases in transport case-insensitively, trim unknown without changing case. Exact map `v2026.8.16:C:1286–1321`: OpenAI/chat aliases → `chat_completions`, responses → `codex_responses`, messages → `anthropic_messages`, Bedrock → `bedrock_converse`. Reading `key_cmd` in the normalizer is not yet forwarding it in the emitter.|
|0.20.5|0.21.1|Remove internal `__explicit_model_allowlist__` and `__discovered_model_catalog__` from models map; literal true discovery marker or explicit `models_discovered:true` → top-level `models_discovered:true`. Runtime `capabilities` at 0.21.0 not in writer's forwarding tuple. `v2026.8.19:C:1348–1597`; `v2026.9.7:hermes_cli/config_providers.py:150–181,276–296`.|
|0.21.2|0.21.3|Persist normalized `key_cmd` and string as well as boolean `discover_models`. `v2026.9.11:hermes_cli/config_providers.py:184–295`; `git show 520e63661c8`.|
|0.21.4|0.21.5|Also `catalog_provider`/`session_affinity_header`; malformed name falls back to URL slug. `v2026.9.21:hermes_cli/config_providers.py:186–300; M:113–168`.|
|0.21.6|1.0.2|Invalid candidate URL raising `ValueError` in `urlparse` skipped; still scan later URL aliases. Placeholder-braced URL may be accepted unvalidated. `git show fb5cbcb25ae`; `Z:hermes_cli/config_providers.py:130–157,293–312`. Fixture `base_url:'http://[',url:'https://ok.example'` with name `Test` now yields `providers.test.api:'https://ok.example'`, absent a conflicting key.|

### C21 — `config-rung-21`

**Owner:** config.md · **Pass and position:** config-migration between #20 and #22. **Sources:** §2 C21.

1. Need due home config without enabled key. Read sorted direct user plugin directories only; prefer plugin.yaml else plugin.yml, skip missing, parse with target YAML reader, parse failure gives empty map; name or directory basename. Omit disabled names, retain order and duplicates. Floor outer enumeration exception resets result to []; write even empty list. No bundled discovery or activation. Test disabled name and malformed manifest: only fallback basename survives. Already enabled, even empty, vetoes; no blanket adoption from 0.21.5.

`config-rung-21` cells: `0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 - - - - - - - - - - - - - - - - - - - - -`

Before 0.20.0–1.0.2, **below floor**, unstamped only through 0.21.4; grandfather discovered installed non-bundled non-disabled user plugins into `plugins.enabled`, do not download or execute them. `v2026.8.3:M:311–380`; `Z:M:360–405`.

### C34 — `config-rung-34`

**Owner:** config.md · **Pass and position:** config-migration after #33 before #35. **Sources:** §2 C34.

1. Copy the exact builtin definitions, neutral names, precedence and prompt renderer per target; use raw config only. Test a builtin rendered prompt and a one-character edit: clear only the former; a nonneutral display name clears independently. Never infer old prompt identity by semantic similarity.

`config-rung-34` cells: `0.20.1 0.20.1 0.20.1 0.20.1 0.20.1 0.20.1 0.20.1 0.20.1 0.20.1 0.21.3 0.21.3 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5`

0.20.1–1.0.2. (1) For mapping display, normalize `str(personality or '').strip().lower()` using TO's neutral-name set; only nonneutral names → `''`, including unknown names. (2) Independently, for mapping agent, `prompt_text` normalizes str/list/nonstring; only nonempty exact member of rendered personality text set → `agent.system_prompt:''`. Keep unmatched manual text **including its original type/whitespace**. Fixture: `agent.personalities:{mine:{system_prompt:p,tone:t}}`, matching `['p','Tone: t']` → `''`; `'my own'` stays. 0.20.1–0.21.2 uses builtins + agent personalities; 0.21.3 adds root definitions, lower precedence than agent. `v2026.8.13:M:647–718`; `git show 44ce128a271`; `Z:hermes_cli/personality.py:47–100`. Value-sensitive so not for unstamped from 0.21.5. Absorbs `0.20.0__0.20.1.files.md:L22`.

### C45 — `config-rung-45`

**Owner:** config.md · **Pass and position:** config-migration after #44 before #46. **Sources:** §2 C45.

1. Copy CONFIGURABLE_TOOLSETS and platform scope at TO, earlier tools_config then tools/toolsets; include only statically proved projected plugin keys. Do not execute registry callbacks. Explicit builtin plus unknown is enough; unknown alone preserves the list with §5 warning. Test prior decline unchanged versus proven explicit tool gaining connections exactly once. Re-evaluate the known list only with the corresponding saved list.

2. Read cache/plugin_toolset_keys.json using the tagged reader when its discovery-in-progress branch is established. A cold projected view takes precedence where supplied. Cached membership is not unconditional live membership; if the only decisive key could differ, keep the residual. `v2026.9.21:hermes_cli/plugins.py:1671-1675`, `v1.0.2:hermes_cli/plugins.py:1046-1104`.

`config-rung-45` cells: `- - - - - - - - - - 0.21.4 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5`

0.21.4–1.0.2. (1) Require mapping `platform_toolsets`, `connections` not among parsed agent.disabled_toolsets. (2) For each list missing connections, require platform allowed and some member's string in TO's configurable or plugin key set (composite alone does not count). If known_builtin_toolsets[platform] list includes connections user declined: skip. (3) Replace list with sorted unique stringified members + `connections`; do likewise for **existing list** of known entries only. CLI explicit `[web]` with no known list → sorted `[connections, web]` when `web` in configurable set; no known list invented. Platform/plugin lookup cannot be guessed: copy target's static keys/allowed platforms; owe indeterminate plugin-only case, never import plugin. `v2026.9.21:M:561–605`; `Z:M:637–679`; `0.21.3__0.21.4.files.md:L25`.

### C49 — `config-rung-49`

**Owner:** config.md · **Pass and position:** config-migration after #48 before #50. **Sources:** §2 C49.

1. Evaluate the home file before shell fallback; no shell-only value can create a removal target. Compare YAML and dotenv independently. Test node24 in both and unrelated node22: remove the former only. Preserve failed-effect behavior, and handle unreadable inputs by A02, not a fictional successful removal.

`config-rung-49` cells: `- - - - - - - - - - - - 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.23.5 0.23.5 0.23.5 1.0.1 1.0.1`

0.21.6–1.0.2. (1) `terminal.vercel_runtime == 'node24'` → delete; do not insert vercel_image. (2) Independently when stripped `get_env_value_prefer_dotenv('TERMINAL_VERCEL_RUNTIME') == 'node24'`, remove assignments to that key in this home's `.env`, not blanking, not just first occurrence. `node22` stays. No environment publishing; absent key is not a reason to create `.env`. Early writer filters defining physical lines under env lock; from **0.23.5** (`git show e49fff4540f; git show f44f7bf41b3`) the special binding editor removes entire recognized quoted-name/multiline binding or refuses lossy decode. From 1.0.1 queue effect after successful rung, before single YAML commit; effect failure warns, does not rewind stamp. `v0.21.6:M:665–683; C:2800–2819`; `Z:M:731–752; C:2466ff`; `0.21.5__0.21.6.files.md:L45`; `1.0.0__1.0.1.files.md:L37`.

### C52 — `config-rung-52`

**Owner:** config.md · **Pass and position:** config-migration at #52, plus first-stamp browser adoption immediately before its stamp. **Sources:** §2 C52.

1. Read installed PM roots and actual OS home. Expand ~ on this host. Ignore environment of the upgrader. An absolute path and an undecided browser field suffice. A relative path with unknown historical base cannot be resolved by using staging cwd. Write provable keys; preserve unresolved bindings and warn. Test PM-supplied executable suppressed and args comma/newline split, relative profile withheld. Split proof is C55, not a second browser write.

`config-rung-52` cells: `- - - - - - - - - - - - - - - - - - - - 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6`

0.22.6–1.0.2. Datum `config.yaml`, reads home dotenv, former platform settings and environment-specific evidence. `needed`: either retired browser key, admissible env move, or newly provable Camofox use, within gate. `v0.22.6:hermes_cli/config_migrations_browser.py:12–201`; `Z:same:12–208`; `0.22.5__0.22.6.files.md:L38–51`.

1. Work with raw `browser` map else `{}`. Pop `backend`, `extension_control` by membership. `backend:false`/trimmed case-insensitive `off` queues notice to disable `browser` toolset, does **not** auto-disable it. No arbitrary replacement `cloud_provider`.
2. In order move `AGENT_BROWSER_{EXECUTABLE_PATH,PROFILE,ARGS,HEADED,ENGINE}` into `browser.{executable_path,user_data_dir,chromium_args,headed,engine}` respectively. Read scoped dotenv layers, then only launch home's process fallback; trim. Existing wins except empty/null/[]; `engine:auto` defers; `headed` already decided only for nonnull trimmed true/1/yes. Skip PM store executable. A live release pins a relative profile against its cwd; offline keep the source and hold the stamp below #52. Args split comma/newline, strip and omit empties. Headed only `1,true,yes,on` → true; engine only `auto,chrome,lightpanda`, lowercase. No `.env` deletion. E.g. `AGENT_BROWSER_ARGS=a, b` → `[a,b]`; explicit nonempty args win.
3. Record proven pre-split Camofox use in sorted `_left_core_used` before stamp (not a plugin install). On the pre-step raw home, nonempty `browser.cdp_url`/`BROWSER_CDP_URL` or truthy `browser.use_gateway` veto; otherwise a stored `browser.cloud_provider` decides (trimmed lowercase `camofox` only); absent selection requires effective nonempty `CAMOFOX_URL`. Mere `browser.camofox` block is not evidence. `v0.22.6:hermes_cli/left_core_migration.py:219–238`; `Z:hermes_cli/left_core_migration/feature_use.py:99–122`. Set `browser` when changed. For unresolved path, launch-only fallback or managed decisions retain the source and hold the dependent stamp; report later rungs owed for that home. Never use the upgrader’s environment. Relative-path first-stamp notice destination changed 1.0.1. `Z:hermes_cli/left_core_migration/rows.py:198; hermes_cli/left_core_migration/migrate.py:127–143`.

Use the tagged `record_core_use` on the same candidate, before stamp. No second save or installation; first stamp is not evidence for the 55 rows.

- Sources and absorbed entries: `v0.22.6:hermes_cli/left_core_migration.py:792–856`; `0.22.5__0.22.6.files.md:L26`; `v0.23.6:hermes_cli/config_migrations.py:816–829,1044–1060`; `hermes_cli/left_core_migration/{homes.py:48–136,platform_use.py:44–79,152–182}`; `1.0.0__1.0.1.files.md:L35`; `0.23.5__0.23.6.files.md:L32`.

### C55 — `config-rung-52`, `config-rung-55`

**Owner:** config.md · **Pass and position:** config-migration inside #52 before stamp and inside #55 after #54; before split cleanup. **Sources:** §2 C55.

1. One pre-stamp snapshot per home. Copy each target’s feature/platform keys, toolsets, disabled aliases and truth parser. Explicit plugin disable vetoes; disabled platform can still qualify via its tools. For DingTalk check credential pair, tools and webhook; for WeCom check bot_id and callback corp_id or apps per tagged rows. Record each proved plugin once. Do not stamp away the only proof while a referenced value can still change membership: hold the indivisible stamp and downstream receipts. Test CDP versus Camofox, and both WeCom rows yielding one mark. First stamp must not newly opt into Labs.

Same cells and algorithm as the preceding `config-rung-52` entry; no second write.

`config-rung-55` cells: `- - - - - - - - - - - - - - - - - - - - - - - - - - - - 0.23.6 0.23.6 0.23.6 0.23.6`

0.23.6–1.0.2. For **stamped** eligible home, visit target's three `left_at=55` rows: DingTalk, WeCom bot, WeCom callback. Use target's home-local effective platform mapping/legacy gateway.json and dotenv; disabled core plugin aliases veto. Evaluate the exact platform use predicates, not mere presence of credentials. New qualifying plugin → `_left_core_used=sorted(set(map(str,existing_list)) | {plugin})`; nonlist treated empty on marking, no reset when no match. Both WeCom rows mark `wecom` only once. No installation or network; an undetermined secret or managed overlay is owed, not affirmative use. Fixture disabled platform with stale credentials → no mark absent other qualifying evidence; two qualifying WeCom rows → `['wecom']`. `v0.23.6:M:816–829; hermes_cli/left_core_migration/rows.py:237–267; hermes_cli/left_core_migration/platform_use.py:44–79,152–182`; `0.23.5__0.23.6.files.md:L32–38`.

Use the tagged `record_core_use` on the same candidate, before stamp. No second save or installation; first stamp is not evidence for the 55 rows.

- Sources and absorbed entries: `v0.22.6:hermes_cli/left_core_migration.py:792–856`; `0.22.5__0.22.6.files.md:L26`; `v0.23.6:hermes_cli/config_migrations.py:816–829,1044–1060`; `hermes_cli/left_core_migration/{homes.py:48–136,platform_use.py:44–79,152–182}`; `1.0.0__1.0.1.files.md:L35`; `hermes_cli/left_core_migration/migrate.py:127–143`.

### A01 — `dotenv-seed-profile`

**Owner:** credentials.md · **Pass and position:** seed-profile-env only slot before dotenv-start and config effects. **Sources:** §2 A01.

1. Roster evaluated in situ, path aliases by physical identity, source bytes before sanitation. For competing undatable variants publish only common outcomes; never place a placeholder over a possible pending copy. Test a missing profile file with root bytes in last copy and first header releases: copy2 versus literal header; existing empty file survives both.

`dotenv-seed-profile` cells: `0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.21.0 0.21.0 0.21.0 0.21.0 0.21.4 0.21.4 0.21.4 0.21.4 0.21.4 0.21.4 0.21.4 0.21.4 0.21.4 0.21.4 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.23.4 0.23.4 0.23.4 0.23.4 0.23.4 0.23.4`

- Datum/scope: `profiles/<name>/.env` / root roster; update tail, **before** root sanitation. Introduced before 0.20.0; last carried 1.0.2.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.20.6|Sorted direct dirs, regex `^[a-z0-9][a-z0-9_-]{0,63}$`, exclude literal `default`. Missing file: copy default regular `.env` with `copy2`, else header. `F:hermes_cli/profiles.py:1229–1278`|
|0.21.0|0.21.3|Also exclude tombstoned dirs, not just invalid ids (`v2026.8.31:hermes_cli/profiles.py:1419–1470`).|
|0.21.4|0.22.5|Require identity file or symlink (even dangling): `config.yaml,.env,SOUL.md,profile.yaml,auth.json,state.db`; ghost shells no longer receive secrets. `v2026.9.21:hermes_cli/profiles.py:333–350,1280ff`; `v2026.9.21:hermes_constants.py:271–288`. Still copies at **both** 0.22.2 and 0.22.1.|
|0.22.6|0.23.3|Placeholder only, no root read for content (`v0.22.6:hermes_cli/profiles.py:1481–1500`). Existing copies not scrubbed.|
|0.23.4|1.0.2|Denied roster traversal: recover only own entitled profile, otherwise propagate denial. Live-only selection; never seed an incomplete delete. `v0.23.4:hermes_cli/profiles.py:485–511`.|

1. Select eligible directories by target's roster; needed iff at least one lacks `.env` (`exists`, not a size check). Never seed root. Record unresolved unreadable/aliased targets rather than assuming an empty file.
2. Newest: UTF-8 literal `# Per-profile secrets for this Hermes profile.\n# API keys and tokens set here override the shell environment.\n# Behavioral settings belong in config.yaml, not here.\n`; POSIX chmod 0600. Marker: destination exists. Old copy uses original root bytes/metadata before root is rewritten. No lock; old copy2 timestamps follow source. No process-based entitlement inference.
3. Fixtures: root `X=PLACEHOLDER\n`, eligible missing child → exact root bytes through 0.22.5, exact header thereafter; missing root → header throughout; empty existing child → empty throughout. Tombstone skipped from 0.21.0; identity-less dir skipped from 0.21.4. `Z:hermes_cli/profiles.py:108–115,1489–1505`.
- Absorbs: `0.20.0__0.20.1.files.md:L139`, `0.20.6__0.21.0.files.md:L44`, `0.21.3__0.21.4.files.md:L43`, `0.22.0__0.22.2.md:L33`, `0.22.2__0.22.1.files.md:L26`, `0.22.1__0.22.3.files.md:L21`, `0.22.3__0.22.4.md:L47`, `0.22.4__0.22.5.md:L46`, `0.22.5__0.22.6.files.md:L34`, `1.0.1__1.0.2.md:L111`. Correct the “already placeholder” lead: `git diff v0.22.5 v0.22.6 -- hermes_cli/profiles.py`.

### A08 — `oauth-consolidate-forks`

**Owner:** credentials.md · **Pass and position:** pool-open first slot before pool-normalize-auth-type. **Sources:** §2 A08.

1. Narrow delta: only 0.21.1 uses broad last-resort matching. Require eligible source era before that destructive fallback. Test two unlabelled unrelated tokens: at proved early target apply historical winner selection, next target or undatable fallback retains distinct grants. Do not publish staged mtime cache. Read all roots and profiles before removing a loser.

`oauth-consolidate-forks` cells: `- - - - - - - 0.21.1 0.21.2 0.21.2 0.21.4 0.21.4 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.23.6 0.23.6 0.23.6 0.23.6`

- Datum `auth.json` and optionally `.anthropic_oauth.json` in named and root homes; each-home (skip root itself); open of single-use provider pool **before** reading pool rows. Introduced 0.21.1; last carried 1.0.2. Root and profile writes must be one transaction.

|First|Last|Behaviour / source|
|---|---|---|
|0.21.1|0.21.1|Anthropic, Codex, xAI. Same-id → matching decoded account/sub/email → shared refresh/access token → first candidate without contradictory identity. Blocks reject contradicting identified accounts. Score max comparable expiry-ms/expiry/last_refresh else JWT exp. In-memory fingerprint only `(profile path,profile mtime_ns,profile singleton mtime_ns)`. `v2026.9.7:G:150–231,274–300,324–444,461–529`.|
|0.21.2|0.21.3|Drop identity-only/fallback-to-first matching for rows: id or shared token; carry row lineage into block heal, otherwise common token. Add persisted per-provider clean mark over *both* homes, both paths and their `(mtime_ns,size)` or null, before locking. `v2026.9.11:G:255–315,345–400,548–625`. Unmatched independent grants survive; cannot restore a grant earlier coalesced.|
|0.21.4|0.21.5|Each signature now `(mtime_ns,size,ino,ctime_ns)`, invalidates v2-field mark (`v2026.9.21:G:387–395`; `v2026.9.21:utils.py:38–49`).|
|0.21.6|0.22.5|Add Nous; flat or nested block tokens, require profile refresh, keep agent-key-only Nous rows. Unmatched `manual:hermes_pkce` is a profile's independent login, unlike bare `hermes_pkce`. `v0.21.6:G:26–68,507–545,604ff`; `git log v2026.9.24..v0.21.6 -- hermes_cli/auth_oauth_grants.py`.|
|0.22.6|0.23.5|Issue time rather than largest expiry decides freshness; same-second JWT issue time breaks ties only with local issue stamp, not expiry. `v0.22.6:G:417–458`.|
|0.23.6|1.0.2|Also declared plugin `single_use_refresh_token` providers; not every plugin OAuth row. Missing declaration inaccessible offline → owed. `v0.23.6:G:26–75,550–569,790ff`.|

1. Distinct actual auth stores only (`samefile` including hardlinks); same check separately for singleton files. Classic/no root source → skip. Never infer identity from equal bytes. Missing stores may be treated as empty to compare; I/O error is not absence. Filter raw pool list by OAuth type, nonempty refresh, or `sk-ant-oat` prefix; Nous row additionally needs nonblank flat refresh. Needed when a **dry run** of steps 2–5 changes authoritative bytes or removes a singleton, not just when cache is missing. Compare current data rather than copying a signature from a backup.
2. For each profile OAuth row pick first eligible root OAuth row by truthy equal id, else same nonempty refresh then access token. Adopt candidate only when strictly fresher (`Z:G:454–495`): both JWT `iat` compare then both `last_refresh`/`obtained_at` then tie; otherwise compare available issue stamps then expiry, finally stamped beats unstamped. Copy exactly `access_token,refresh_token,expires_at,expires_at_ms,last_refresh`, dropping missing/None winner fields; set `_POOL_STATUS_FIELDS` null (`last_status,last_status_at,last_error_code,last_error_reason,last_error_message,last_error_reset_at`; also `status_cleared_at` from 0.21.6, `git show a564f777469 -- hermes_cli/auth.py`, `Z:A:952–954`). Preserve root row identity/metadata. Strip matched profile row even if root won. A bare profile `hermes_pkce` row can instead match root singleton **only when root has no OAuth rows**. Unmatched/manual API rows stay. Delete provider list key if no retained rows (not empty local shadow).
3. For device blocks (`openai-codex,xai-oauth,nous`) require profile dict with refresh and nonempty root dict; prefer dict `tokens`, else flat. If pool lineage or common nonempty token, fresher profile replaces root *block*; always remove matched profile block. For Anthropic, if profile singleton decodes with nonblank access, root has grant, and files not aliases: adopt fresher into root singleton else first root PKCE-suffix OAuth row when it exists; remove profile singleton. This path does **not** require a pool-row ID match. `Z:G:573–610,680–747`.
4. If adopted, synchronize root singleton and first exact `hermes_pkce` root row using same ordering. Stage changed root auth, adopted root singleton via camel-case writer, changed existing profile auth; never leave profile deletion without winning root material. `Z:G:748–769,846–877`. Stopped auth locks: profile then root in production; no wait, no OS lock artifacts in stage.
5. Completion = no remaining eligible fork, not a refresh test. Clean-pass cache (from 0.21.2) is private `{provider:[profile_path,sig,anthropic_singleton_sig,root_path,sig,anthropic_singleton_sig]}`; missing sig = null; filter old mark keys to strings with list values. New marks only for clean/absent/alias path, not dirty pass until next clean pass (`Z:G:402–440,821–859`). Paths/stat tied to **committed** originals, never stage/fake values. Compare stat arity, structure and actual file identity, not fixed inode/clock. Two-field authentic mark suggests ≥0.21.2, four-field ≥0.21.4, datum cache only. Missing cache is not work on auth.
6. Fixtures: same ID, root older, profile newer → preserve root ID, newest pair, null statuses, remove profile provider slice. Different IDs, unrelated tokens, no identity → merged at 0.21.1, distinct thereafter. Old/fresh signature same size+mtime, replaced inode → 2-field versus 4-field cache behavior. Agent-key-only Nous vs identical refresh-bearing row at 0.21.6 → former retained, latter consolidated. Compare earlier `iat` and longer expiry against later `iat` and shorter expiry → latter wins from 0.22.6. Plugin-only provider positive declaration at 0.23.6 → same matching as built-ins; unknown declaration → untouched/owed. Alias both auth files → no strip. Multiple equally fresh profiles without ordering evidence: never invent last rotation.
- Absorbs: `0.21.0__0.21.1.files.md:L43,L160`, `0.21.1__0.21.2.md:L92,L98`, `0.21.3__0.21.4.files.md:L44,L150`, `0.21.7__0.22.0.md:L163`, `0.22.1__0.22.3.files.md:L90`, `0.23.5__0.23.6.files.md:L59`, `1.0.1__1.0.2.md:L266`.

- Absorbs: `0.22.1__0.22.3.files.md:L85`; `0.22.2__0.22.1.files.md:L72`; `0.22.5__0.22.6.files.md:L61`.

### A09 — `oauth-consolidate-forks`

**Owner:** credentials.md · **Pass and position:** pool-open inside oauth-consolidate-forks immediately before per-provider matching. **Sources:** §2 A09.

1. Only 0.23.6 onward for plugin branch. Copy builtin declaration set anthropic, openai-codex, xai-oauth, nous. An installed plugin manifest alone is not the return of get_provider_profile. A proved static equivalent declaration and owner may take the ordinary pool path. If unavailable, keep both candidates and skip dependent prune/seed and clean signature for that provider. Test a declared builtin and unregistered lookalike; only builtin reconciles. Clone hygiene is a different caller.

Same cells and algorithm as the preceding `oauth-consolidate-forks` entry; no second write.

### H13 — `nous-grandfather-welcome-guest`

**Owner:** credentials.md · **Pass and position:** welcome-guest after H30 before H12. **Sources:** §2 H13.

1. On proved local Desktop backend only, evaluate deduplicated launch/root candidates; if alternatives all imply identical owner and write, that result is determinate. Otherwise retain all unresolved candidates. Copy source selection, GUEST_MODEL and shared projection at TO. Recheck under auth then shared transaction; abort on mismatch. The only machine write is H12. Test missing key plus real message versus false flag, no message or conflicting shared identity.

`nous-grandfather-welcome-guest` cells: `- - - - - - - - - - - - - - 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 - - - - - - - - - - - - -`

- H owning `auth.json` plus R `shared/nous_auth.json`, Desktop **local backend** startup. 0.22.0–0.22.4 including branch order 0.22.2 then 0.22.1; dropped at 0.22.5. Coordinate with credentials, one write sequence only. (1) Require known local Desktop launch; resolve effective Nous state and actual source (launch first, root fallback; not a shared-only grant). `auth_method=='anonymous'`, `welcome_claim` key absent, including false/null **not eligible**. (2) Search launch then root DB, de-duplicated: `SELECT 1 FROM sessions s WHERE s.model=? AND EXISTS(SELECT 1 FROM messages m WHERE m.session_id=s.id) LIMIT 1`, binding `nous/welcome`; missing or unreadable DB → no. (3) Recheck identity with shared store; different guest/account wins, no write. (4) Set `welcome_claim:true` at source; publish only permitted schema-1 projection with real timestamp, not a clone of auth. Never mint a grant or fabricate history. Apply H12 only on success. Treat auth/shared locks as stopped, preserve transaction order. Unknown launch/override → owe without stamping every profile. Fixture guest plus positive conversation plus same shared identity → true at source and qualifying mirror; shared mismatch or no messages → unchanged. Neither `true` nor `false` alone proves grandfathering (new guests also carry the key).
- Single variant: `v0.22.0:hermes_cli/welcome_trial.py:132–168`, `hermes_cli/anon_auth.py:995–1023`, `hermes_cli/auth_nous.py:435–498`; removal `git diff v0.22.4 v0.22.5 -- hermes_cli/{welcome_trial,free_tier_bootstrap}.py`. Absorbs `0.21.7__0.22.0.md:L28`, `0.22.2__0.22.1.files.md:L80`.

### H12 — `welcome-mark-machine`

**Owner:** home-layout.md · **Pass and position:** welcome-guest immediately after successful H13 source and mirror write. **Sources:** §2 H12.

1. Root-scoped OS-user Hermes marker as resolved below. Need successful grandfather in this invocation; never infer from a guest flag alone. Write {} via marker writer even over reservation. No alternative marker writes. Test same successful guest and previous reservation → primary marker {}; failed H13 → no machine change. Last 0.22.4; 0.22.5 retains settlement only.

Cells: `- - - - - - - - - - - - - - 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 - - - - - - - - - - - - -`

|First|Last|Delta|Source|
|---|---|---|---|
|0.22.0|0.22.4|Only as the success tail of grandfathering; no call at next target.|v0.22.0:hermes_cli/welcome_trial.py:132-151|

Absorbs: `0.21.7__0.22.0.md:L28`, `0.22.2__0.22.1.files.md:L80` (coupled to guest claim).

### H30 — `welcome-settle-reservation`

**Owner:** home-layout.md · **Pass and position:** welcome-guest first, on serve bootstrap before grandfather/claim. **Sources:** §2 H30.

1. Read trial_reserved across the target’s marker locations; require exact object {"trial":"reserved"} somewhere and current or shared is_guest_state with welcome_claim is True. Write primary {} only. A second path can still report reserved: unchanged primary is a fixed point, never purge secondary. Test false/absent key, no reservation and real shared stamped guest. No mint, network or process claim.

Cells: `- - - - - - - - - - - - - - 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0 0.22.0`

|First|Last|Delta|Source|
|---|---|---|---|
|0.22.0|1.0.2|Same reservation and strict guest predicate; separate from removed grandfather.|v0.22.0:hermes_cli/welcome_trial.py:115-129|

Absorbs: serve-boot reservation side effect; no separate pair entry identified.

### H05 — `skills-sync-target-stock`

**Owner:** home-layout.md · **Pass and position:** skills-stock process stock before cleanup H06, finish category descriptions, manifest then optional lock before skill-sync. **Sources:** §2 H05.

1. Each home at actual sync. Copy TO stock inventory, relative paths, content fingerprints, essential/suppression lists and shipped skill data as inert resources with tag and source path. Reproduce package branch and lock below. No code in the package runs. Test missing new stock, edited existing package, deletion with retained origin, relocated exact optional package and tracked path. Only fresh/unchanged eligible packages install or update; only exact untracked optional gets a provenance row.

2. Discover TO skill names and relative destinations, restrict to ESSENTIAL_SKILLS when the target opt-out marker exists. Respect suppressions except essential. For each in release order compute TO directory digest (modern MD5 over sorted relative native paths encoded UTF-8 followed by bytes, skipping runtime caches). Recover an orphan backup then resolve eligible renames. External index wins; remove only identical shadow and corresponding origin. For untracked existing destination record only identical stock; if absent copy and then record. Tracked missing means deleted, not reinstall. Unchanged upstream skips hashing local. Empty old hash takes current local baseline; differing edits survive. Replace proved unchanged origin via backup and rollback, accepting the target’s exact legacy hash when allowed. Only update origin on success. `v1.0.2:tools/skills_sync.py:103-205`, `v1.0.2:tools/skills_sync.py:228-384`.
3. Run H06 before category descriptions and sorted manifest serialization, then read skills/.hub/lock.json or initialize version 1 and installed map. For optional entries skip already tracked names/paths, resolve expected or unique relocated destination; require identical directory hash. Record source official, identifier official/{install_path}, trust_level builtin, scan_verdict backfilled, content_hash from tagged skills_guard (fallback directory digest), install_path, tagged file list, metadata.backfilled_from optional-skills, same UTC ISO timestamp for installed_at and updated_at. Only on additions persist indent 2, ensure_ascii=False plus LF at final tag. `v1.0.2:tools/skills_sync_optional.py:23-85`, `v1.0.2:tools/skills_sync_optional.py:193-233`. Probe by differing package, manifest or lock output; second pass no new origin or timestamps. No external fetch or claiming unavailable source bytes. Fixtures apply at every variant, plus runtime cache included versus ignored and an archived name crossing 0.21.6.

Cells: `0.20.0 0.20.0 0.20.0 0.20.0 0.20.5 0.20.6 0.20.6 0.21.1 0.21.1 0.21.1 0.21.1 0.21.1 0.21.6 0.21.7 0.21.7 0.21.7 0.21.7 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 1.0.0 1.0.0 1.0.0`

|First|Last|Delta|Source|
|---|---|---|---|
|0.20.0|0.20.4|Monolithic sync and optional lock. Historical package hash and manifest writer.|v2026.8.3:tools/skills_sync.py:455-566,675-950|
|0.20.5|0.20.5|Use revised writer and package traversal.|v2026.8.19:tools/skills_sync.py:482-593,702-977|
|0.20.6|0.21.0|Cache-aware matching; preserve exact earlier-origin evidence.|v2026.8.27:tools/skills_sync.py:711-1012|
|0.21.1|0.21.5|Split optional helper; continue unconditional absent-upstream subtraction outside essential-only.|v2026.9.7:tools/skills_sync.py:363-418|
|0.21.6|0.21.6|Retain active/archive baselines.|v0.21.6:tools/skills_sync.py:396-459|
|0.21.7|0.22.1|Use this lock helper; do not infer stock identity from a same-name path.|v0.21.7:tools/skills_sync_optional.py:193-233|
|0.22.3|0.23.6|Use updated sync and optional helper together.|v0.22.3:tools/skills_sync.py:396-459|
|1.0.0|1.0.2|Use current hub lock serialization and hash helper.|v1.0.0:tools/skills_sync_optional.py:193-233|

Absorbs: stock side of the H06 crosswalk; optional lock write is not a separate remote sync.

### H06 — `skills-clean-bundled-provenance`

**Owner:** home-layout.md · **Pass and position:** skills-stock after H05 package decisions before its manifest save. **Sources:** §2 H06.

1. Derive names from target discovery over its own tagged skills tree, never the final tag or the user copy. No remote lookup. Essential-only skips full subtraction. Test obsolete manifest key with archived directory: removed through 0.21.5; retained next target. Do not unlink the skill merely for this subtraction.

`skills-clean-bundled-provenance` cells: `0.20.0 0.20.0 0.20.0 0.20.0 0.20.5 0.20.5 0.20.5 0.21.1 0.21.1 0.21.1 0.21.1 0.21.1 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6`

- H `skills/.bundled_manifest`, update-tail bundled sync, before 0.20.0–1.0.2. **Only the name-removal pass is data-only**, conditional on a proven complete TO stock-name set. An empty set from a missing checkout is *not* an empty bundle. Source of truth is the package's selected bundle (`HERMES_BUNDLED_SKILLS` override possible); for the stock release derive names at implementation time from the tagged tree and TO's `_discover_bundled_skills`, not from a user's current `skills/` or a newer release. A nonstandard or unidentified package for which the set is not available is owed; do not strip provenance. Never delete a skill directory. Do not mix in installation of optional skills or baseline adoption by content comparison.
- Needed: eligible full sync (no `.no-bundled-skills`), existing parseable manifest, complete authoritative name set, and nonempty `cleaned` below. (1) Strip/skip empty lines; split on first colon, trim name/hash, name-only = empty hash, later duplicates win. (2) `removed = manifest.keys() − bundled_names`; from 0.21.6 subtract `present` = active skill names per `_iter_active_skill_mds()` (frontmatter, directory basename fallback) union direct **directory basenames** in `skills/.archive/`. No timestamp/age test. (3) Remove exactly those keys, write sorted `name:hash\n` lines with TO's empty-output behavior. Completion is no qualifying keys, not absence of manifest. Do not create a manifest just to run cleanup. Order after sync rename/classification and before optional provenance backfill; external state means report instead of claiming a synthetic full sync. Absorbs `0.21.5__0.21.6.files.md:L79`; core name discovery `v2026.8.3:tools/skills_sync.py:199–240`, Z:`tools/skills_sync.py:162–185`.

|First|Last|Delta/source|
|---|---|---|
|0.20.0|0.20.4|Remove all upstream-absent names regardless of a local copy. Empty output is a newline; temporary-file replacement. `v2026.8.3:tools/skills_sync.py:113–139,166–195,918–935`|
|0.20.5|0.21.0|Same content; preserve existing file mode/owner instead of replacing with mkstemp mode. `v2026.8.19:tools/skills_sync.py:204–226`|
|0.21.1|0.21.5|Empty output is zero bytes, not a newline. Opt-out/essential-only still does not clean. `v2026.9.7:tools/skills_sync.py:112–140,400–411`|
|0.21.6|1.0.2|BOM-aware read, narrowed to names absent from both active and archived trees; old eager deletion would make retained built-ins appear user-authored. `v0.21.6:tools/skills_sync.py:113–134,434–450`; Z:same:439–459.|

- Fixture: stock contains only `keep`; `keep:h\nretired:q\ngone:z\n` and `skills/.archive/retired/`. Through 0.21.5 expect only `keep:h\n`. From 0.21.6 retain `keep:h\nretired:q\n`. Opt-out preserves the original bytes. With no remaining entries compare variant-specific empty serialization. On standard installations target skill-name lists themselves vary by release even when this algorithm is unchanged; derive the input set **at the migration target**, not the variant's first tag. No install level marker.

### H15 — `setup-latch-returning-user`

**Owner:** home-layout.md · **Pass and position:** returning-user only slot after setup-adopt. **Sources:** §2 H15.

1. Resolve only persisted launch choice or a unique equivalent result; do not use the first directory. Read raw launch config. Coerce nonmaps onboarding and seen to {}, set setup_intro to boolean true only if not already true, atomic target config writer. Test no guide, one session without messages → true; no launch agreement → no mutation. Removed at 0.22.0.

`setup-latch-returning-user` cells: `- - - - - - - - - - - - 0.21.6 0.21.6 - - - - - - - - - - - - - - - - - -`

- H launch `config.yaml`; onboarding.state RPC. 0.21.6–0.21.7 only. (1) Skip if setup profile found or latch set. (2) Check any ordinary named profile without `.setup-profile.json`, else if launch `state.db` exists test ≥1 session row (messages **not** required). (3) Only if positive mark `onboarding.seen.setup_intro` through TO's `mark_seen`; no guide creation, chat or reset. Do not treat a fresh empty DB, SOUL or anonymous auth as proof of prior use. Fixture launch home with one zero-message session and no guide → latch; no session and just empty skeleton → unchanged. Variant `v0.21.6:hermes_cli/setup_profile.py` (`git grep -n 'settle_returning_user\|_install_has_history' v0.21.6`); `v0.21.7:hermes_cli/setup_profile.py:146–188`. Cannot guess launch home from machine preference. 0.22.0 ignores latch; don't translate it into `onboarding.run`. Absorbs `0.21.6__0.21.7.md:L143`, `0.21.7__0.22.0.md:L58`.

### J10 — `jobs-missing-next-slot`, `jobs-offset-reanchor`, `jobs-expression-reanchor`

**Owner:** cron.md · **Pass and position:** jobs-scan after jobs-honor-pause, missing then offset then expression in one early-return traversal. **Sources:** §2 J10.

1. Use the common clock contract below. Load only one raw job set; carry actual changed fields through the same save. Use ported TO schedule evaluator, never run third-party code or send a job. Test missing next on valid enabled recurrence versus paused, manual, and invalid expression. Only eligible next is synthesized; exact changes in offset and expression fixtures below.

`jobs-missing-next-slot` cells: `0.20.1 0.20.1 0.20.1 0.20.1 0.20.1 0.20.6 0.21.0 0.21.0 0.21.0 0.21.3 0.21.3 0.21.5 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6`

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

`jobs-offset-reanchor` cells: `0.20.1 0.20.1 0.20.1 0.20.1 0.20.1 0.20.6 0.21.0 0.21.1 0.21.1 0.21.3 0.21.4 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.21.5 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6`

`cron/jobs.json`, ticker after missing-slot repair. Needed: eligible `cron` row, absolute stored instant reached, **aware** stored offset differs from `now` offset, and original naive wall date+time still *greater* than `now`'s wall clock. Extra guards below. Requires successful C.

|First|Last|Behaviour / first source|
|---|---|---|
|F|0.20.0|Recompute from current time if due instant but future wall time. `v2026.8.3:J:2356-2400`.|
|0.20.1|0.20.5|Pause authority first. `v2026.8.13:J:2756-2786,2850-2891`.|
|0.20.6|0.20.6|Terminal gate. `v2026.8.27:J:3451,3550-3587`.|
|0.21.0|0.21.0|Admit recurring error; skip manual where `manual_run_at==next_run_at` **as stored strings**. `v2026.8.31:J:3891-3936`.|
|0.21.1|0.21.2|Exact completed-occurrence branch before offset test. `v2026.9.7:J:2932-2946`.|
|0.21.3|0.21.3|New C and pending-slot precedence. `v2026.9.14:J:2919-2941,3135-3156`.|
|0.21.4|0.21.4|Impossible early completion no longer shadows repair. `v2026.9.21:cron/occurrences.py:21-45`.|
|0.21.5|0.22.5|Compare UTC instants (fold-safe); wall test remains naive. `v2026.9.24:J:2920-2942`.|
|0.22.6|Z|Skip jobs with valid pinned zone entirely. `v0.22.6:J:3009-3032,3198-3224`.|

1. Apply shared gates; compare source raw `utcoffset()` and walls, not normalized wall time for the future test. On nonempty recomputation save `next_run_at` and skip that tick. Legitimate DST boundary can satisfy these guards and skip a slot; copy TO rather than invent a catch-up. 2. On same calendar day now `14:00+02:00`, stored `21:00+10:00`, expr `0 21 * * *`, authoritative current zone fixed at +02 → `21:00+02:00`; equal offsets/no future wall/naive source/manual exact match in protected releases/pinned after 0.22.6 → unchanged. No timezone-migration log for this repair. Absorbs `0.20.0__0.20.1.files.md:L108`, `0.21.4__0.21.5.md:L76,L179`, `1.0.1__1.0.2.md:L279`.

`jobs-expression-reanchor` cells: `- - - - - 0.20.6 0.21.0 0.21.1 0.21.1 0.21.3 0.21.4 0.21.5 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6 0.22.6`

`cron/jobs.json`, ticker **after** offset repair. Needed: eligible due `cron` instant no longer on current expression, not an authorized exception, with computable C. Never use on a settled future slot.

|First|Last|Behaviour / first source|
|---|---|---|
|0.20.6|0.20.6|All mismatches of normalized due instant, except terminal jobs. `v2026.8.27:J:1069-1102,3646-3679`.|
|0.21.0|0.21.0|Exempt string-exact manual run; allow recurring error. `v2026.8.31:J:3891-3900,4003-4022`.|
|0.21.1|0.21.2|Differentiate offset migration from edit; completed-occurrence branch first. `v2026.9.7:J:2801-2837,2932-2960`.|
|0.21.3|0.21.3|New C/pending-slot precedence. `v2026.9.14:J:2980-3008,3135-3165`.|
|0.21.4|0.21.4|Ignore impossible completion as above. `v2026.9.21:cron/occurrences.py:21-45`.|
|0.21.5|0.21.5|UTC due comparison. `v2026.9.24:J:3157-3168`.|
|0.21.6|0.22.5|Do not reanchor intentionally parked quota recovery or unreachable retry at exact slot + same expr. `v0.21.6:J:3084-3123`.|
|0.22.6|Z|Normalize into job's pinned zone where valid, new croniter pin. `v0.22.6:J:3073-3114,3190-3235`.|

1. Determine lattice match by `prev=croniter(str(expr),dt+1s).get_prev(datetime)`, `abs((prev-dt).total_seconds())<1`; can't check (missing expr/croniter, exception) → **match**, no rewrite. Normalized matches → leave. If normalization shifted naive wall time **and raw time itself matches**, leave for one live catch-up from 0.21.1; do not append `timezone_migration_catchups.jsonl`. Otherwise if quota/retry guards apply, leave parked even though off-lattice (`quota_hold_until==next_run` and `quota_hold_cron_expr==expr`, or `unreachable_retry.at==next_run` and `.expr==expr`; `v1.0.2:J:1108-1164,3076-3112`, `v1.0.2:cron/quota_hold.py:is_recovery_fire`, `v1.0.2:cron/unreachable_retry.py:is_retry_fire`). Else recompute C, set first raw row's `next_run_at` iff nonempty. No synthetic fire/claims.
2. Fixture at 11:00 UTC, expr `0 9 * * *`, stored today 10:00 UTC → tomorrow 09:00 UTC; matching manual string blocks from 0.21.0. Expr `0 4 * * *`, stock `04:00+00`, current Brussels (06:00 local), now later: old guard skips to tomorrow, new classifier leaves current slot; matching quota/retry fingerprint survives from 0.21.6, edited expression does not inherit exemption. Absorbs `0.20.6__0.21.0.files.md:L47,L53`, `0.21.0__0.21.1.files.md:L54,L63`, `0.21.2__0.21.3.md:L68`.

### J11 — `jobs-offset-reanchor`, `jobs-expression-reanchor`

**Owner:** cron.md · **Pass and position:** jobs-scan inside J10 offset then expression slots, never an additional scan. **Sources:** §2 J11.

1. Apply the historical offset and lattice gates while carried, including a pinned candidate before 0.22.6. Cannot infer a previous process’s override or former now. Use actual now; no clock rollback, fake occurrence or catch-up. Test identical future-wall due slot immediately before and at pin protection; latter skips the offset repair. Keep old proof on unresolved historical branches.

Same cells and algorithm as the preceding `jobs-offset-reanchor` entry; no second write.

Same cells and algorithm as the preceding `jobs-expression-reanchor` entry; no second write.

### G04 — `routing-import-mirror`

**Owner:** gateway.md · **Pass and position:** route-load first before routing-normalize-entry. **Sources:** §2 G04.

1. Use real sessions_dir, str(Path(...).resolve()) with tagged string fallback, never scratch. Read root/profile and DB as selected by TO; preserve namespaces, no default empty-scope adoption. When lock-path selection is unknown compare both complete staged outputs including retired keys and JSON. Publish identical common result only, hold divergent scope and dependent healing. Test overlapping DB and mirror, unrelated scope and retired-only row.

`routing-import-mirror` cells: `0.20.1 0.20.1 0.20.1 0.20.4 0.20.4 0.20.6 0.20.6 0.20.6 0.20.6 0.21.3 0.21.4 0.21.4 0.21.6 0.21.6 0.21.6 0.21.6 0.22.1 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.22.3 0.23.5 0.23.6 0.23.6 1.0.1 1.0.1`

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.20.0|Import only missing valid entries.|`v2026.8.3:gateway/session.py:1284-1393`|
|0.20.1|0.20.3|Include active-turn fields; mirror failure after successful primary save is nonfatal.|`v2026.8.13:gateway/session.py:1374-1428,1572-1586`|
|0.20.4|0.20.5|Select active or explicit store.|`v2026.8.18:gateway/session.py:1295-1392`|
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
- 0.20.4 — active-scope DB accessor, unless explicit DB pinned; failure is fallback, not permission to borrow root. `v2026.8.18:gateway/session.py:1295-1392,1444-1535,1660-1703`.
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

- Absorbs: `0.22.2__0.22.1.files.md:L103`; `0.22.5__0.22.6.files.md:L77`.

### G09 — `gateway-release-handed-off-receipts`

**Owner:** gateway.md · **Pass and position:** owner-boot after sessions-compression-source before Bot title displacement. **Sources:** §2 G09.

1. Read target Platform, bundled names, aliases and registration evidence. Do not equate on-disk executable with a registered lane. Test Yuanbao before and after 0.23.1; canonical case versus padded in set variant; late extracted lane without proof holds both keys, title and lineage. Never use missing receipt as proof of displacement.

`gateway-release-handed-off-receipts` cells: `- - - - - - - - - - - - - - - - - - - - 0.22.6 0.22.6 0.22.6 0.23.1 0.23.1 0.23.3 0.23.3 0.23.3 0.23.6 0.23.6 0.23.6 0.23.6`

- Datum / scope: `state.db` / each-home; start of owning gateway, not an instruction to perform a handoff. Introduced 0.22.6; last carried 1.0.2. The old durable receipt prevents restore **even when no work is in flight** (`v0.22.6:gateway/session_local_recovery.py:427–445`).
- Needed: existing `gateway.local_policy.v1:*` whose valid JSON `entry.session_id` joins the **current** physical target, target has non-NULL `session_key IS NOT` receipt route, target source positively identifies a messaging platform, and lineage (default `[owner]`) is a list of strings. Earlier moved segment alone is not due. Marker: the policy and legacy-binding keys for that owner no longer exist; no release stamp or positive date marker.

|First|Last|Behaviour|First source|
|---|---|---|---|
|0.22.6|0.23.0|For each moved row test `_messaging_platform(source)` locally.|`v0.22.6:gateway/session_local_recovery.py:427–445`; `v0.22.6:hermes_state_local.py:172–267`|
|0.23.1|0.23.2|`yuanbao` is no longer intrinsically a messaging lane: requires external registration. On a copied home without it, leave receipt and title alone.|`v0.23.1:gateway/config.py:217–268`; `git diff v0.23.0 v0.23.1 -- gateway/config.py plugins/platforms/yuanbao`|
|0.23.3|0.23.5|Build the allowed label set from platform values, bundled names/aliases and registry; pass set into the atomic binding operation. Exact membership matters: unlike direct `Platform(label)` normalization, padded/mixed-case stored source is not itself a member.|`v0.23.3:gateway/session_local_recovery.py:441–463`; `v0.23.3:persistence/sqlite/authority/_local.py:102–115`|
|0.23.6|1.0.2|DingTalk, Feishu, QQBot, WeCom (including callback), Weixin cease to be builtin lanes. Use only provable target registration/aliases. Indexed query at 1.0.0 keeps TEXT affinity on historical numeric IDs; the boot scan does not supply `target_ids`.|`v0.23.6:gateway/config.py:223–307`; `v0.23.6:gateway/session_local_recovery.py:498–524`; `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:14–44`|

1. After routing import and owner/provenance repair, before title displacement or local receipt restore, select the candidate map using `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:14–44`, in the staged authority store. Do not create an epoch or load plugins. Re-read inside the write unit. Unproven plugin source: retain and report `gateway-lane-identity`; do not classify by “not local”.
2. For each validated lineage deduplicate `[owner,*lineage]` in order. Copy the target tuple `(session_key,source,user_id,chat_id,chat_type,thread_id,display_name,origin_json,transport_profile)` including NULL values to other existing segment rows. Walk back along contiguous compression-ended predecessors to segment head; if owner differs and has a nonempty title, transfer only over empty/lower-ranked head title (equal wins at head). Clear both titles first, then set head title/source/hidden. Delete **only** both owner keys for successful handoffs, in the same transaction. Exact SQL `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:45–106`.
3. Stopped-means-stale: strip in-process epoch acquisition/assertion, never mutate live authority state; operate only on proven store. Non-determinism: none for known lanes. Fixtures across variants: receipt O names current T on Telegram while stored route is local; lineage `[O,T]`, O not compression-ended, O has user title, T auto title. Expect O identity copied from T, title moved to T with source/hidden, two owner keys gone, unrelated receipt intact. Same route, missing current target or `lineage:42` → byte-identical. For set variant include an unavailable plugin name → no mutation; for older variant use target's own positive Platform evidence. Absorbs `0.22.5__0.22.6.stores.md:L51`.

- Verified: Across every release in `src/hermes_upgrade/__init__.py:8–33`, compare `git show TAG:<path>` for the named functions and callees, including absent files. AST comparisons of `compact_settled_api_payloads`, `release_handed_off_receipts`, and `release_superseded_bot_chat_at_boot` first find them at 0.22.1/0.22.6/0.22.6; all switch owner code at 0.23.3. Compare `git diff v0.23.2 v0.23.3 -- gateway/session_{api_media,local_recovery,bot}.py persistence/sqlite session_rules/api_payloads.py`; `git diff v0.23.5 v0.23.6 -- persistence/sqlite/authority/{_admission_owner,_runtime}.py`; `git diff v0.23.6 v1.0.0 -- persistence/sqlite/{authority/_runtime,gateway/_local_lineage}.py`. Do not treat type hints, log wording, indexed vs unindexed equivalent lookups or a storage API move alone as different encoded data.
- Also absorbs: `1.0.0__1.0.1.stores.md:L141`.

### H22 — `install-publish-identity`

**Owner:** home-layout.md · **Pass and position:** room-handoff prerequisite on first real identity demand, before any authority comparison; callable earlier from room-open. **Sources:** §2 H22.

1. One physical default root, install_id, not each profile. Demand only, not blanket new IDs. Validate and publish below; never treat new identity as old authority. Test absent, uppercase valid, bad UTF-8, BOM and malformed hex. No log salt merely for opening a room: the separate logging helper runs on log demand only.

2. Under staged publication re-read root/install_id as stripped lower-case, match `^[0-9a-f]{32}$`. A valid value is returned even on a read-only root without rewriting. FileNotFound or decodable malformed text → mint once after second read; I/O or Unicode error → unavailable, no overwrite. Use uuid4 hex plus LF, secure 0600, reread validated committed bytes. Failure gives no ephemeral identity; stop authority-dependent work. Preserve lock-file convention `.install_id.lock` (POSIX empty, Windows initial NUL when empty), no stale holder as identity. Compare equality across homes, not generated bytes. Existing matching ID suppresses mint. `v1.0.2:hermes_cli/install_identity.py:23-84`. No unrelated request for `log_hash_salt` (`v1.0.2:gateway/platforms/helpers.py:502-536`).

Cells: `- - - - - - 0.21.0 0.21.1 0.21.1 0.21.3 0.21.4 0.21.4 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6 0.21.6`

|First|Last|Delta|Source|
|---|---|---|---|
|0.21.0|0.21.0|UTF-8; explicit sibling tempfile, flush, fsync, replace, sync directory and reread.|v2026.8.31:hermes_cli/install_identity.py:74-126|
|0.21.1|0.21.2|Separate read result and mint permission; same publication invariant.|v2026.9.7:hermes_cli/install_identity.py:66-108|
|0.21.3|0.21.3|Atomic text helper, secure mode and directory sync.|v2026.9.14:hermes_cli/install_identity.py:61-84|
|0.21.4|0.21.5|Use Hermes directory creation policy.|v2026.9.21:hermes_cli/install_identity.py:61-85|
|0.21.6|1.0.2|Read UTF-8-sig, also on reread.|v0.21.6:hermes_cli/install_identity.py:50-86|

Absorbs: identity prerequisite of `0.22.5__0.22.6.stores.md:L73`; earlier identity calls are demand-only.

### G12 — `rooms-handoff-standalone`

**Owner:** gateway.md · **Pass and position:** room-handoff after room-open and H22, before room-driver and room-replay. **Sources:** §2 G12.

1. Use install:<validated hex>, suffix :gateway-store, Windows sid: plus current process SID or uid: plus decimal POSIX uid. Use target clock after finding fences. No identity → no handoff, no receipt. Test existing and missing targets, local epoch 1 → fence 2 → target 3; retain foreign authority. After interruption retry fenced IDs without duplicate epoch/event on known destinations.

`rooms-handoff-standalone` cells: `- - - - - - - - - - - - - - - - - - - - 0.22.6 0.22.6 0.23.0 0.23.0 0.23.0 0.23.0 0.23.0 0.23.0 0.23.0 0.23.0 0.23.0 0.23.0`

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.6|0.22.7|Fence standalone authority, copy eligible rooms to root gateway, receipt source.|`v0.22.6:gateway/hosted_rooms_gateway_import.py:49-97`|
|0.23.0|1.0.2|Exclude router claims in shared copying helper.|`v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29`|

- Root `shared-state.db` AND root S / startup before canonical service and repeated once after ready; separate from forward import, which the shared opener can perform first. Introduced 0.22.6; last carried 1.0.2. Needed = actual sibling source, durable local installation identity, and handoff schema absent or eligible live local/fenced-unreceipted room. No named-profile fan-in, no global import-complete flag.
- 0.22.6 — `v0.22.6:gateway/hosted_rooms_gateway_import.py:49-97,120-183`; source demote then destination copy with `only=`.
- 0.23.0 — also omit router claims before cloning; both triggers retained. `v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29,69-115`; `v1.0.2:gateway/session_hosted_service.py:326-355`.
- Algorithm: (1) Resolve local `install:<install_id>`, handoff `<local>:gateway-store`. Page live rooms, CAS local authority to handoff epoch+1, append authority.lost; never delete source. Establish `hosted_room_gateway_handoffs(room_id PK,handed_at)` on this feature's access. (2) Select fenced ids without source receipt; exclude destination rooms **and retired_ids** from copy. Shared copier only=missing; skip unscoped rows and driver leases/router claims. For sorted missing append authority.claimed at next_seq in destination, increment epoch again, bump revision/next_seq/time; INSERT OR IGNORE `gateway.hosted.owner.v1:<room_id>` with host owner. (3) After destination commit record ALL fenced ids, even known or retired, at common time. Repeat after ready; offline no interventions → no change. Error after demotion leaves retryable fence, not successful handoff. Exact `v1.0.2:gateway/hosted_rooms_gateway_import.py:66-149`; `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py` (`git grep -n 'def import_fenced_rooms\|def record_room_handoff' v1.0.2`). Fixture local epoch 1 → source handoff 2, dest local 3 with distinct events; known dest untouched, both marked. Use H22 and the actual OS owner. Stale runtime writer checks never authorize superseded generation; strip process bootstrap, compare clock/owner as parameters. Source marker, not mere dest existence. Absorbs `0.22.5__0.22.6.stores.md:L73`, `0.22.7__0.23.0.md:L36`, `1.0.1__1.0.2.md:L251`–`L252`.

### K06 — `kanban-scheduled-deadlines`

**Owner:** kanban.md · **Pass and position:** board-open inside scheduled_until ADD after failure fields before ID rebuild. **Sources:** §2 K06.

1. Use time contract below, no previous time-zone inference. Marker grammar is copied, not natural-language parsing. Test date-only UTC 1970-01-02 → 86400, offset equivalent → same, malformed tail → NULL, existing column → no rearm.

2. Within scheduled_until_add savepoint after actual ADD and with task_events present select `SELECT t.id,e.payload FROM tasks t JOIN task_events e ON e.rowid=(SELECT MAX(rowid) FROM task_events WHERE task_id=t.id AND kind='scheduled') WHERE t.status='scheduled' AND t.scheduled_until IS NULL`. Parse JSON or {}, string reason only. Copy the marker regexes, punctuation, separator and unread-tail checks exactly. Replace decimal comma with dot and trailing Z/z with +00:00. datetime.fromisoformat, attach configured zone only for naive values else local timestamp fallback, int(timestamp()). On invalid input leave NULL. `UPDATE tasks SET scheduled_until=? WHERE id=?` for matches. Roll back ADD with backfill on error. Existing column closes gate even for NULL. `v1.0.0:hermes_cli/kanban_db_schedule.py:15-126`, `v1.0.2:hermes_cli/kanban_db_connect.py:1156-1172`.

`kanban-scheduled-deadlines` cells: `- - - - - - - - - - - - - - - - - - - - - - - - - - - - - 1.0.0 1.0.0 1.0.0`

- K / owner open; introduced 1.0.0. Needed = existing `tasks` lacks `scheduled_until`, **not** NULL deadline on an existing column. Completion and ≥1.0.0 marker = column present.

|First|Last|Behaviour|Source|
|---|---|---|---|
|1.0.0|1.0.2|Atomic first-add from the most recently inserted scheduled event.|`v1.0.0:hermes_cli/kanban_db_connect.py:967–975,1156–1172`; `v1.0.0:hermes_cli/kanban_db_schedule.py:22–84,107–130`|

1. `SAVEPOINT scheduled_until_add`; add nullable INTEGER. Only on successful ADD and events table present: select `t.status='scheduled' AND t.scheduled_until IS NULL`, join the event whose **rowid** is `MAX(rowid)` for this task and `kind='scheduled'`. Before TEXT-ID rebuild. Never use MAX(id), event timestamp, latest event of any kind or an older parsable event.
2. Decode `json.loads(payload or '{}') or {}`, skip invalid JSON/non-object and nonstring reason. Copy parser at source: first case-sensitive `SCHEDULED_UNTIL`, optional whitespace around `=`/`:`, allowed leading quoting, ISO date or date+time, comma or dot fraction (≤6), optional offset or Z/z. Reject unread numeric tails/truncated times; allow trailing prose. `datetime.fromisoformat`, explicit Z normalized to +00:00; naive uses configured timezone or server local, date-only midnight. Only non-None epoch updates (0 is valid). Release savepoint; on failure roll back and release, rethrow. No wake/status transition.
3. Never-guess/non-determinism: don't substitute upgrade host timezone for unknown original zone; derive configured zone only with evidence, preserve/report unresolved row and source reason (`ctx.owe`, first-add cannot be replayed later). Fixture: scheduled events `e-9` and later-inserted `e-10` with `SCHEDULED_UNTIL=1970-01-01T00:00:00Z - wait` → 0; malformed `9:20`, ready status, no event or existing column NULL → unchanged NULL. Absorbs `0.23.6__1.0.0.stores.md:L59`, `1.0.1__1.0.2.md:L214`.

### S01 — `sessions-kanban-worker-source`

**Owner:** state-backfills.md · **Pass and position:** `worker-retag` keeps its historical slots as no-write variants. The read-only notice candidate test and refusal guard do not depend on running it. Refer to [the owning routine](state-backfills.md#sessions-kanban-worker-source) for the full release resolver, transaction and evidence contract. Neither a plausible path nor a PID/event can establish that this dispatcher used the default callback and reached that sweep; a completed receipt is a veto, not missing-write authorization.

`sessions-kanban-worker-source` cells: `0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.20.0 0.21.6 0.21.6 0.21.6 0.21.6 - - - - - - - - - - - - - - - -`

## 4. Input-error policy

References are keyed to §2. Use the actual target loader, not a blanket final-version repair at every earlier step. “Hold” identifies the minimum dependency set, not permission to publish a partial pair. A required write that cannot be isolated stops the atomic pair before publication. Keep the preimage even when the target recreates a file.

|ID|Condition|Release behavior|Tool action|Scope held|
|---|---|---|---|---|
|C01|Unreadable, malformed or wrong root|Floor read_raw_config returns {} on parse failure while read_user_config_raw raises (`v2026.8.3:hermes_cli/config.py:2933-3017`). Final load can serve memory/newest good; migration rejects FailedConfigRead, not a missing file.|Keep the held home byte-identical, including dotenv and diagnostic sidecars; name the affected file.|Home config and consumers|
|A02|BOM, NUL or undecodable/managed input|Final pre-reader skips UTF-32, rewrites decodable UTF-16, sanitizes supported lines; read failures return without repair.|Apply target sanitation and exact binding editor where lossless. Preserve inaccessible file; do not shadow it or delete related keys. Managed-only access is an access error, not proof of corruption.|File and dependent settings|
|A03|Broken JSON, unsupported shape or read error|Final parse failure tries copy2 to .json.corrupt and returns empty in memory; unsupported shape returns empty, systems is translated, OSError propagates.|Outside a held home only, stage best-effort diagnostic bytes and `copy2` metadata with protected original and prior sidecar in rollback. No diagnostic write when held. Translate recognized legacy shape; never serialize empty fallback as recovery. Stop joins on unreadable input.|Participating auth stores|
|A30|Duplicate Anthropic IDs, nonconvergent normalization|Last index for ID receives the priority rewrite, potentially overwriting another row or making no stable progress.|Report and preserve the provider slice unchanged.|Affected provider slice|
|A12|Address normalizes to empty|Reader strips trailing slashes; cannot establish a valid binding.|Use same normalized view, retain unbindable row without borrowing another endpoint; no repeated dirty write.|One pool entry|
|H14|Eligible hermes-setup directory, no setup role, unreadable or nonmapping metadata|0.21.5 loader returns None; writer starts from an empty map, sets role and saves.|Preserve original in rollback image. At that target only, reproduce role: setup even for parse failure; keep other keys on valid maps. If save fails do not invent role.|Profile only on write failure|
|J20|Mixed suggestion array|A live exact-ID mutation that reaches its match first can save the array; encountering junk first raises.|Leave file unchanged, no invented request, scoped damage diagnostic.|Suggestions file only|
|J19|Unchanged tagged CHECK substitution and proved rejecting status CHECK|Tag can repeat unchanged rebuild.|For proved rejection preserve and report J19; unknown dependencies are reported as unknown and use the literal tagged rebuild.|Status rebuild only|
|J14|Malformed jobs.json|Final load retries strict=False, flattens jobs maps (id or key), wraps bare lists, replaces invalid nested jobs with [], drops nondicts, clamps invalid repeat.completed to nonnegative int or zero. Invalid top scalar, unreadable or failed retry raises.|Use target loader only, save repaired objects under jobs writer with replace only for unmergeable and failed peek. Keep preimage. Never save after hard failure, including nested settlement.|Jobs document on failure|
|J17|Malformed record or incomparable sequence values|Unreadable records skipped; mixed sort keys can abort the drain.|Skip as reader does, never invent a sequence. On sort failure hold all ordered dispositions, including suppression write-back; independent job work may proceed.|One pending directory|
|G11|Source access or copy failure|Real absent source may get zero receipt; failed copy rolls back source savepoint, handoff retries.|Reproduce zero only on established absence. Retain prior successful sources, no failure receipt, no dependent fence or projection of supposed copy.|Source and dependent rooms|
|G13|Lost or invalid identity with preexisting local authority or fence|Mints on missing or malformed, not read failure; selects only exact matches.|Run identity routine if demanded; keep unmatched rooms and fences, no rebinding by resemblance. Restore matching original identity from trusted backup for those rooms.|Unmatched rooms only|
|G15|Ahead-of-log cursor or nonadvancing page|Raises projection error for cursor at or beyond next_seq or empty/stuck page below tip.|Retain committed prefix, apply complete pages transactionally, do not synthesize missing events or claim completion. Do not invent a contiguous-sequence check beyond the tagged reader.|Affected room projection|
|K14|Distinct selected board entries share one device/inode|An ordinary SQLite open mutates the inode both names share.|Hold all aliases before writable preflight, report group; no notice.|Affected board names only|
|K01|Damaged board|Tagged repair checks, backs up, REINDEXes recognized index-only errors and rechecks.|Use K11/K12, discard failed repair only on the affected board; stock object loss on declared rebuild is silent.|Affected board only|
|S07|Bad UID progress with no done key|Integer conversion can raise; done-key presence bypasses it. Later rowid scan fixes text MAX, not invalid cursor.|Honor genuine done, resume valid chunks; never zero a bad cursor. Stop dependent layout and version advance.|State store ladder|
|S09|Duplicate or coercion-colliding IDs|Display update addresses ID, refusal logic converts IDs; no uniqueness repair here.|Reject ambiguous writes, preserve queue and counts. Permit read projection, hold completion when skipped work cannot be represented.|Affected IDs and queue|
|S10|Unfilled display slots at nonpositive IDs|Increasing page scan begins at zero; legacy projection can still read.|Finish reachable pages, preserve unreachable rows; bound loop and do not fabricate positive IDs or full coverage.|Unreachable display rows|
|S11|Malformed or nonobject JSON on an eligible edge|Exact guards may skip or leave markers unchanged; a real reopen can fail.|Run tagged work, publish eligible numbered stamp, and report store and offending row ID only.|Report only unless the tagged operation fails|
|S21|Incomplete ordered media correspondence|One tagged sweep may change only some inline parts.|Publish the actual sweep, report store only; a later reached sweep may change more.|Affected API authority store|
|Q01|Corrupt main store or candidate replacement|Final writer renames the damaged entry and moves only WAL/SHM before opening fresh. Malformed-schema repair is a different branch.|Follow staged quarantine without clobbering older backups (Q05); hold malformed catalogue until staged repair is safe. Use snapshot policy only in its owning path.|Affected store, or shared authority|
|O18|Duplicate run IDs and reached `run_idempotency_run_id` creation|Tag's independent ADDs remain committed before index failure.|Publish the prefix, keep both rows, name store and index. No later chmod.|Affected runs store only|
|Q06|Disagreeing typed schema versions|First-row gates and a later whole-table UPDATE can erase contradictory evidence.|Read all rows before writes; hold the affected family with a named damage diagnostic, not a §4 notice.|Affected store family only|
|F04|Broken index or orphan shadows|Known stale layout can rebuild or detach for fail-open; structural damage can escape recovery.|Stage tagged stale recovery, detach only recognized objects, preserve messages and deferred recovery state. Unknown collision stops destructive DDL and dependent stamp.|Index and dependent rung|
|F06|Bad consumed cursor or occupied trash destination|Recognized interrupted teardown can continue; full rebuild can replace an obsolete frontier without reading it.|Run tagged full replacement first. Stop at nonprogress in the actual consumer; preserve progress, no overwrite or unconditional optimizer.|Reached cursor consumer/dependent layout or trash destination|

## 5. Notices

Run only the predicates below. Remember the preimage finding if a stamp or later removal hides it; deduplicate by item and affected physical scope and suppress if later proved resolved. Require the relevant release window in §2 or a surviving incompatible input. No blanket notices for unused services. A purely private or unrecorded condition cannot be detected offline: fail closed on printing, not on preservation. Text is literal, without interpolated paths, client IDs, tokens, addresses, payloads or exception strings.

Kind (b) means a difference from ordinary update. Most are conditional on the older caller reaching the work with its missing input; K10 is instead directly established by a proved target selection and the tool’s scope boundary. K10 remains (b), since (a) means the warning also occurs on ordinary update. Do not claim a conditional historical request would certainly have succeeded. Each row cites its §2 evidence.

### (a) Same as a real update without further action

|ID|Read-only condition|Final notice|
|---|---|---|
|A01|Eligible absent destination, root source present and competing admissible eras give different content or eligibility|Profile settings were not copied. Verify the starting version and the profile’s original settings.|
|A08|Unmatched distinct OAuth candidates where the 0.21.1 fallback alone would discard one and eligibility cannot be dated|Two sign-ins were preserved. Verify which account each profile should use.|
|A19|Configured MCP client with tokens, no valid issuer proof and malformed binding or colliding basename|A saved MCP sign-in could not be verified. Reconnect that server before use.|
|A26|Known extracted adapter has retained grant or approval data and no verified successor import receipt|Integration sign-in data was preserved. Check access with the replacement plugin.|
|A28|Nonempty WhatsApp session tree at the retained path and no confirmed successor migration|WhatsApp session files were retained. Check the linked device in the client.|
|A29|Retired Copilot cache exists and Copilot remains selected without a known current grant|The old Copilot cache is not used. Sign in again if prompted.|
|D03|Only a persisted installation-side Desktop failure report for an unreadable legacy secret; without one no offline predicate|Desktop could not transfer a saved secret. Unlock the system store and enter it again.|
|H08|Eligible active legacy exporter lines: a nonblank legacy assignment, a true ATIF or ATOF enable and an empty or absent selector (exact-key parse)|Relay exporter settings were not converted. Run hermes migrate relay with the Relay plugin installed.|
|H09|Blank selector plus generated Relay file and migrated legacy lines, or eligible active legacy lines with that blank selector|The Relay exporter file may not be selected. Set HERMES_NEMO_RELAY_PLUGINS_TOML to the intended file.|
|H29|Retired Meet active pointer present with a nonempty meeting reference|The old meeting cannot be resumed from its saved pointer. Start a new meeting if needed.|
|D06|Only installation-side explicit client diagnostic of rejected aggregate entries; otherwise suppress|Some Desktop drafts could not be recovered. Check saved conversations.|
|J06|Saved drift_alerted on a job still differing from its saved settings|A retired schedule warning is still recorded. Review the job’s settings.|
|J07|Enabled unpinned job with old routing snapshot and differing effective defaults|A scheduled job now follows current defaults. Pin its model and provider if required.|
|J09|Claimed legacy record without definitive matching send receipt|Delivery is uncertain. Check the destination before sending again.|
|J16|Terminal disposition and matching execution still queued with no reconstructible settlement evidence|A delivery result is missing. Check the destination and run history; no resend was attempted.|
|S04|Persisted pending cross-home import with retired or rejected identifiers|Some conversations remain in the original profile. Review them there.|
|S06|Unadopted worker child below nonworker parent with a still-unresolved continuation or subscription across that edge|Worker history remains separate. Check the conversation and its subscription.|
|F05|At a carried target through 0.23.0 with native tokenizer unavailable and an admitted external word layout: viable native claim (positive integer high-water and runnable integer cursor) the worker cannot finish, or this pass detached native triggers and wrote their native stale marker. Exclude inline-only and malformed or nonpositive frontiers; suppress after clean retirement.|The native CJK search index still needs work. To finish it on Hermes 0.23.0 or earlier, run `hermes sessions optimize-storage` with the native tokenizer installed. Hermes 0.23.1 or later retires this index instead.|
|O09|Legacy Matrix crypto_store.pickle present without proof of equivalent migrated keys|Old Matrix encryption keys cannot be imported here. Back up the original store and verify the device.|
|O10|Selected Holographic provider with unrecognized shards or facts demonstrably missing required vectors|Holographic data was kept. Verify the store with its matching provider.|
|O12|Honcho block with pinPeerName but no corresponding current pin|Review the old Honcho peer selection with the installed provider.|
|O15|Selected Hindsight with legacy-only effective configuration and no replacement settings|Review the old Hindsight configuration and mode in the replacement provider.|
|O16|Identified plugin-owned database with explicit pending vendor migration or incompatible-version marker, not merely a database extension|A plugin store needs its own migration. Follow that plugin’s upgrade instructions.|

|J21|Still-queued old-format Bot Chat mail object with nonempty string id, home and content, a string profile (including empty), present sequence, and object job; no matching canonical admission or definitive refusal receipt under cron §3 J21|An older queued Bot Chat result now waits for a live owner of its chat. The former local fallback sender is no longer available.|

|G29|Save-result only: the update summary's unlink of the root `.multiplex_opt_out_rewritten` marker committed|gateway.multiplex_profiles: false is retired and was rewritten to true; one gateway per host serves every profile. A per-profile gateway is `gateway.standalone: true` in that profile's config (temporary shim) or `--force`.|

|C57|Save-result only: committed #52 conversion reported removal of the stored backend-off selector|Browser automation was off under the stored backend setting. That setting was removed. To keep browsing off, disable the `browser` toolset in `hermes tools`.|

|Q09|POSIX modes, no `state.db` to open, and the file-creation umask removes owner read from SQLite's 0644 (umask with 0400), so the fresh store keeps owner read (Q09)|The file-creation umask removes owner read. The new session database was created with owner read kept; review the umask.|

|Q08|Save-result only: a committed state-open open whose release would publish `cache/schema_columns.json` without owner read, so the file is not written (full condition in PASSES §4)|The file-creation umask removes owner read. The session schema cache file was not written; Hermes rebuilds it in memory. Review the umask.|

### (b) Differences from a real update (conditional unless directly proved)

|ID|Read-only condition|Final notice|Remedy or limitation|
|---|---|---|---|
|C45|Eligible explicit list with no static witness but an unresolved plugin key and no recorded decline|A plugin tool list could not be checked. Review Connections for that platform.|Set platform_toolsets for the affected platform to include connections if intended; see §2.|
|C52|Undecided destination with relative profile or executable needing unknown cwd, or locally recorded unresolved reference to a launch-only value|Browser settings were not fully transferred. Check the browser profile and executable before use. Remaining config migrations were left for Hermes to run at startup.|Set browser.user_data_dir and browser.executable_path to original absolute paths, and browser.engine when needed.|
|C55|Pre-split eligible row with unresolved referenced credential or overlay that can flip the use test after all vetoes|Use of a former built-in integration could not be verified. Check its plugin settings.|No automatic reconstruction; restore the corresponding browser.cloud_provider or platform settings and review the plugin.|
|C58|A forced run admits a home whose raw `config.yaml` has an explicit supported stamp syntax with an integer value below 33|The `config.yaml` version stamp is older than the supported floor (33). The config was left unchanged.|The whole ladder and stamp advance are withheld. Hermes 1.0.2 admits explicit stamps of at least 12; below that it refuses too.|
|A09|Distinct candidate stores with matching forkable OAuth material for a provider whose single-use declaration cannot be established|A plugin sign-in could not be reconciled. Check both profiles before refreshing.|No guaranteed historical merge command. Load the original provider and verify both sign-ins before using either.|
|H13|Anonymous state lacks claim key, qualifying conversation and compatible shared state exist but possible local launch selections disagree|Earlier guest eligibility could not be confirmed. Check the original Desktop account.|No 1.0.2 grandfather command. Retain the original account; do not edit the trial marker.|
|H07|Sync configured with local sync state and pending manifest adoption indicator or recorded outstanding remote choices; no success evidence|Cloud skill choices could not be recovered. Check installed skills against the original account.|No 1.0.2 core manifest-adoption command; manually restore choices from the original account.|
|H15|Returning-user check positive with no guide and unset intro, but possible launch profiles would write different files|The earlier setup introduction could not be assigned to a profile.|No equivalent 1.0.2 latch; review current onboarding separately.|
|J11|Surviving enabled off-zone cron row with evidence of a former mismatch, unresolved original zone or missed guarded slot, and no completion/manual/hold explanation|A previous schedule adjustment could not be reconstructed. Check the next run and time zone.|Set timezone and review the next scheduled run. There is no replay of the former wall clock.|
|G04|Two viable cold paths or scope selections give different output for overlapping mirror and DB entries with no persisted discriminator|Routing history has conflicting locations. Check the original gateway profile before resuming.|No universal 1.0.2 scope merge. Restore the original sessions directory and start the original profile.|
|G09|Otherwise valid handed-off local receipt targeting a plugin-only source with unresolved registration|A messaging handoff was preserved. Check the original platform plugin before using that conversation.|Restore the platform registration and restart the gateway for the boot retry; no guarantee after conflicting changes.|
|S22|An active or compacted message in an admitted store has SQLite integer id ≤ 0 and SQL NULL display_order or display_identity; both slot columns are declared|Some legacy messages could not receive display ordering. Review the original transcript.|From 0.21.4 the writable display scan starts at zero and omits active/compacted rows with nonpositive IDs. Earlier full reads could fill the slots; 1.0.2 does not. These IDs are damaged input (S10); neither pass nor warning renumbers or fills them.|
|S23|On stored pre-reopen evidence in one admitted store, the 0.21.3 marker selector matches a writable child but the 0.21.4 selector excludes it for a branch/delegate marker, tool source or an earlier start than the parent; unreadable proof is not a match|Some older reset children no longer qualify for automatic lineage marking. Check the original conversation before resuming.|The final reopen still marks eligible children but excludes older same-key children with explicit branch/delegate provenance, tool source or an earlier start. Capture the old reset boundary before any selected reopen clears it. No standalone writer.|
|G28|The shared persisted launch selection proves a named profile is multiplex-served from a different physical home, and its own distinct admitted ledger contains pending, attempting or failed obligations|Undelivered replies remain in a profile ledger that the multiplexed gateway no longer reads. Check that profile before retrying.|A proved multiplex-served named profile can retain pending, attempting or failed replies in its own ledger. From 0.21.5 the gateway reads its process-home ledger. A real separate launch can still read the profile’s ledger; never move rows or spend attempts offline.|
|K13|An available in-installation board selected by the ordinary explicit-slug poll has a case-insensitive tui subscription with an exact chat ID in the old-but-not-new delegate-descendant set of the same positively evidenced stored seed. Require the actual created_source column, tagged preferred chains and a stored delegate marker or marked physical-child relationship. Before any board copy or open, every present SQLite family member must be a regular in-scope file with no leaf symlink|Some Kanban notifications may remain tied to an older TUI session. This release no longer reclaims those subscriptions when you resume the former chat. The upgrade left the subscriptions and their cursors unchanged.|The final live session poll still reclaims reachable marked descendants. A stored subscription reached only by the older preferred walk stays under its exact original ID. Only the ordinary explicit-slug poll’s available, local SQLite family supplies a witness; no owner election or cursor change.|
|K10|A board-open startup selection uses a persisted board database pin whose resolved physical destination is outside the installation; no ambient override or external board read is evidence|A configured Kanban board was left untouched because it is outside this installation. Back it up and upgrade it separately.|Leave both the pin and external database unchanged; use a separate upgrade for that board.|
|S01|Recognizable CLI worker candidates with at least one matching workspace prefix not receipted as done in that store; evaluate even if no pass runs, and do not suppress on a pin alone|Some worker conversations could not be distinguished from chats. Check the original board workspace.|No automatic retag in 1.0.2. Review original workspace and dispatcher; this tool does not replay a historical spawn.|
|O11|RetainDB enabled with pending replay rows and an eligible former provider open|Pending RetainDB messages were not sent. Check the provider queue before retrying.|No 1.0.2 core replay command. Restore the matching provider and check remote acknowledgements before replay.|
|O13|Eligible Honcho session with nonempty prior_history.txt and no migration success indicator|Old Honcho conversation history was not uploaded. Check the original workspace.|No 1.0.2 core importer. Compare with the original workspace before any provider-side import.|
|O14|Honcho configured with eligible matching owner, nonempty eligible memory files and no recorded transfer for that material|Local memory was not uploaded to Honcho. Check the original peer before transferring anything.|No 1.0.2 core uploader. Compare the files with the original peer using the matching provider.|

The target reads `platform_toolsets` at `v1.0.2:hermes_cli/config_migrations.py:646-669`, browser keys at `v1.0.2:hermes_cli/config_migrations_browser.py:53-122`, and `timezone` at `v1.0.2:hermes_time.py:103-127`. For a known Camofox selection the release specifically suggests `hermes plugins install camofox` (`v1.0.2:hermes_cli/config_migrations_browser.py:86`); installation alone does not recreate historic proof. The gateway retry is `v1.0.2:gateway/session_authority.py:1887`. No promise that a replacement plugin implements its withdrawn predecessor’s command.

## 6. Unknowns

- **Actual differences per user: UNKNOWN.** No installation or historical launches were examined. A prior environment, original cwd, service profile, enabled registry and cloud response cannot be reconstructed from their absence. A contemporaneous launch record or successful service receipt would decide. The 20 count is an upper set of difference types, not a claim about successful remote execution.
- **Silent client-only cases:** no verified installation-side diagnostic for D03 or D06, or universal pending marker for H07 or O16. The predicates are deliberately non-firing absent explicit proof. A documented client export or durable provider receipt is needed; do not inspect live client state. For provider uploads local presence alone cannot prove non-delivery.
- **Successor compatibility: UNKNOWN** for the extracted adapters, old session stores and vendor databases. Obtain the exact successor reader and a documented format/receipt contract. Never execute it to probe eligibility.
- **Machine and stock prerequisites:** machine markers here are Hermes files, not OS secrets. Register their destinations explicitly; if external marker staging is not authorized, H12/H30 cannot be published as specified. Matching bundled resources and target-specific scheduler semantics must be available offline. Prove parity with tagged package manifests, path/hash fixtures and timezone transition fixtures; no downloaded content or executing skill bodies.
- **Evidence limits:** this is a static specification. No Hermes process, sandbox, plugin or network was used. Exact branch selection for damaged nonstandard schemas, unusual filesystem aliases, and interrupted third-party writers remains UNKNOWN without the failing preimage, target startup trace and integrity checks. Do not turn these into unconditional successful conversions.
