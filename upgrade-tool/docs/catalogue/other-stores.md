# Catalogue: other-stores

## 1. Data in this area

**Census.** For each `t=git_tag(r)` in `upgrade-tool/src/hermes_upgrade/__init__.py:8–33` (data order), ran `git grep -nE "\.db['\"]|\.sqlite3?['\"]|sqlite3\.connect\(" "$t" -- '*.py' ':!tests'`. This includes nested `apps/`, `plugins/`, optional skills, scripts and nested plugin tests: a match is not necessarily a writer. Checked named constructors/DDL with `git show "$t:$owner"`; also searched browser images without extensions, provider calls, Matrix SDK and platform adapters. In the roster below, a span includes **every** listed release between its endpoints, not just snapshots. H = each-home; R = root. `A` = `v2026.8.3`, `Z` = `v1.0.2`. In citations expand `M=hermes_cli/observability/shared_metrics.py`, `R=gateway/platforms/api_server_response_store.py`, `I=gateway/platforms/api_server_run_idempotency.py`, `V=agent/verification_evidence.py`, `D=plugins/platforms/discord/recovery.py`, `Y=plugins/memory/holographic/store.py`, `Q=plugins/memory/retaindb/__init__.py`, `X=plugins/platforms/matrix/adapter.py`. “First” means first **in this chain** unless otherwise stated.

|Id / home-relative path|Scope; first–last bundled|Catalogue and owner / enumeration|
|---|---|---|
|S `state.db`|H; floor–Z|**state-schema**, **state-fts**, **state-backfills**; gateway tables/route imports → **gateway**, cron/board cross-store work → respective catalogues. `A:hermes_state_common.py:186–380`; through 0.23.2 `hermes_state_schema.py`; from 0.23.3 `persistence/sqlite/_schema.py`, `_schema_ddl.py`. Telegram topic bindings are in S, not another file (`A:hermes_state.py:8468–8567`).|
|H `shared-state.db`|R; 0.21.2–Z|**gateway**; hosted rooms previously used state.db; parent of `profiles/`, not each named home. `v2026.9.11:gateway/hosted_rooms.py:402–426`; from 0.23.3 `persistence/sqlite/gateway/_hosted_store.py`; `Z` there `:41–90`.|
|K `kanban.db`, `kanban/boards/<slug>/kanban.db`|R; floor–Z|**kanban**; one default plus actual nondefault board directories, not an arbitrary `*.db` crawl. Board selection and override `A:hermes_cli/kanban_db.py:418–449`; `Z:hermes_cli/kanban_db.py:487–567`.|
|P `projects.db`|H; floor–Z|**kanban** (projects); `A:hermes_cli/projects_db.py:50–95,159–174`, `Z:hermes_cli/projects_db.py:114–133`.|
|E `cron/executions.db`|H; floor–Z|**cron**; `A:cron/executions.py:20,37–62`; same file also opened by incidents (`Z:cron/incidents.py:53–75`).|
|N `cron/notepad.db`; L `cron/deliveries.db`|H; N 0.20.1–Z; L 0.21.1–Z|**cron**; `git grep -nE 'notepad.db|deliveries.db' v2026.8.13 v2026.9.7 -- cron`; `Z:cron/notepad.py:32–50`, `Z:cron/delivery_queue.py:77–89`.|
|R `response_store.db`; I `runs_idempotency.db`|H; R floor–Z; I 0.21.0–Z|**other-stores**; R inline through 0.22.2 `A:gateway/platforms/api_server.py:780–813`, then `v0.22.1:R:39–85`; I `v2026.8.31:I:34–95`. Different stores; no import between them.|
|V `verification_evidence.db`; M `telemetry/shared_metrics/metrics.sqlite3`|H; floor–Z|**other-stores**; `A:V:60–73,101–150`; `A:M:50–57,197–257`. M is **not** shared between profiles.|
|D `gateway/discord_message_recovery.db`|H; floor–Z|**other-stores**; `A:D:18–42,55–112`. `discord_recovery.db` is a WAL log label. No second standalone platform message-recovery SQLite opener in the census.|
|X `platforms/matrix/store/crypto.db` or `matrix/store/crypto.db`|H; floor–Z|**other-stores**, SDK-owned. In each home inspect both paths without merging. Select the populated legacy directory in preference to new, **not** a rename or database import (`A:hermes_constants.py:247–282`; `Z:hermes_constants.py:711–723`). Floor captures path at module scope `A:X:532–535`; per-adapter scoped resolution by 0.21.1; final `Z:X:639–647,1032–1056`. `crypto_store.pickle` alongside is not a SQLite file.|
|Y `memory_store.db` or explicit Holographic `db_path`|H; floor–0.21.6|**other-stores**; resolve recorded `plugins.hermes-memory-store.db_path`, `$HERMES_HOME` / `${HERMES_HOME}` relative to owning home; default otherwise. `A:plugins/memory/holographic/__init__.py:150–172`, `A:Y:116–128`. From 0.21.7 core no longer opens even the default; preserve any plugin-defined per-chat/user shards; no blanket name-based repair. `Z:plugin-catalog/holographic.yaml:1–6`.|
|Q `retaindb_queue.db`|H; floor–0.23.5|**other-stores**; `A:Q:367–393,544`, `v0.23.5:Q:184–205,346`; from 0.23.6 retained file, no bundled queue opener, no move/drop. `Z:hermes_cli/memory_provider_migration.py:46–53`.|
|G `plugin-data/<plugin>/data.db` or supplied filename|H; 0.20.4–Z|**other-stores** (needs plugins); path helper `v2026.8.18:plugins/plugin_storage.py:54–76`, `Z:plugins/plugin_storage.py:27–47`. Enumerate actual plugin directories but do not assume every DB-shaped file uses a particular schema.|
|B `browser-profile/<browser>/Default/{Cookies,Network/Cookies,Login Data,Login Data For Account,Web Data}`|H; 0.20.6–Z|**other-stores** (Chromium). Enumerate existing browser dirs; initial consented snapshot can have other browser-owned files too. `v2026.8.27:hermes_cli/browser_connect.py:448,505–515,564–586`; `Z:hermes_cli/browser_connect.py:413–423,460–535`.|
|F `honcho.json`; J `hindsight/config.json`|H; bundled F floor–0.21.5, J floor–0.21.4|**other-stores** provider boundary, **not SQLite**. Do not confuse their fallback user-global `~/.honcho/config.json`, `~/.hindsight/config.json` or Honcho remote sessions with a local DB. `v2026.9.24:plugins/memory/honcho/client.py:103–118`, `v2026.9.21:plugins/memory/hindsight/__init__.py:258–280`.|

**Per-release roster:** `base=S,K,P,E,R,V,M,D,X`. Additions below are cumulative **only as stated**. Parentheses are raw grep line counts, not numbers of products. Same roster on a line = same set of writers for each named release.

|Release(s) with grep counts|Stores in addition to base (F,J are non-SQL companions)|
|---|---|
|0.20.0 (149)|Y Q; F J|
|0.20.1 (166), 0.20.2 (167), 0.20.3 (167)|Y Q N; F J|
|0.20.4 (170), 0.20.5 (170)|Y Q N G; F J|
|0.20.6 (175)|Y Q N G B; F J|
|0.21.0 (201)|Y Q N G B I; F J|
|0.21.1 (207)|Y Q N G B I L; F J|
|0.21.2 (215), 0.21.3 (217), 0.21.4 (243)|Y Q N G B I L H; F J|
|0.21.5 (247)|Y Q N G B I L H; F|
|0.21.6 (263)|Y Q N G B I L H|
|0.21.7 (258), 0.22.0 (259), 0.22.2 (259), 0.22.1 (298), 0.22.3 (313), 0.22.4 (313), 0.22.5 (308), 0.22.6 (314), 0.22.7 (317), 0.23.0 (317), 0.23.1 (319), 0.23.2 (322), 0.23.3 (248), 0.23.4 (250), 0.23.5 (250)|Q N G B I L H|
|0.23.6 (253), 1.0.0 (258), 1.0.1 (259), 1.0.2 (259)|N G B I L H|

**Negative controls:** `hermes_state.db` exclusion, `memory/main.sqlite` external OpenClaw input, `./app.db` optional MCP example (`A:hermes_cli/profiles.py:212`, `A:optional-skills/migration/openclaw-migration/scripts/openclaw_to_hermes.py:2229`, `A:optional-skills/mcp/fastmcp/templates/database_server.py:13`). `probe.db`, `lost_and_found.db`, `recovered-state.db`, working snapshots/copies and retired-WAL bundles are salvage inputs/outputs, not extra live ledgers (`Z:persistence/sqlite/admin/_recovery.py:320,1077,1235`, `Z:hermes_cli/doctor_state.py:319`). `git grep -nE 'state_work.db|assigned.db|delivery.db|s\.db|state_copy.db|snapshot.db|Thumbs.db|thumbs.db|persistence\.sqlite' TAG -- '*.py'` distinguishes test fixtures, filenames ignored by other tools, and Python module names. No upgrading archives, Chromium credential values, or any `:memory:` fallback.

**Independent cross-check.** At each tag parsed Python constants in V,D,Q,Y,I,R, the inline API owner and M; extracted `CREATE (UNIQUE |VIRTUAL )?(TABLE|INDEX|TRIGGER) IF NOT EXISTS <name>`, then SHA-256 of sorted distinct names joined by LF without terminal LF. Runs of identical digest started at 0.20.0 (24 names, `db71296764db`), 0.21.0 (26, `45f6fc29b6b5`), 0.21.1 (28, `9399bf038840`), 0.21.7 (17, `de5bfd2bd2e6`), 0.22.1 (22, `218ab73d8281`), 0.23.6 (21, `e1a7bc863d08`); digest prefixes only. That test cannot see changed PKs, ADDs, read gates or row rewrites: those were checked separately in the tagged bodies. Pre-floor existence is positive evidence, not an extrapolation from A: `v2026.7.30:gateway/platforms/api_server.py:672`, `v2026.7.30:V:112`, `v2026.7.30:D:60`, `v2026.7.30:Y:17,181`, `v2026.7.30:Q:359`, `v2026.7.30:M:207`.

## 2. Floor

Use `0.20.0__0.20.1.stores.md:L176–193,L206` and the tagged ranges here. Absence of optional stores/rows is normal. Use `sqlite_schema`, `PRAGMA table_info/index_list/index_info`, actual application KV stamps, **not** `PRAGMA schema_version` or the highest stamp elsewhere. Except where noted, no positive strictly-older discriminator; missing one IF-NOT-EXISTS object can mean interrupted initialization, not an older release.

|Datum|Recognizable 0.20.0; older-than-floor test|
|---|---|
|R|`responses(response_id TEXT PK,data TEXT NOT NULL,accessed_at REAL NOT NULL)`, `conversations(name TEXT PK,response_id TEXT NOT NULL)`; unversioned. No old discriminator (`A:gateway/platforms/api_server.py:801–813`). I absent from floor code; its absence is **not** old evidence.|
|V|`meta(key,value)` with text `schema_version='1'`; `verification_events(id,created_at,session_id,cwd,root,command,canonical_command,kind,scope,status,exit_code,output_summary)`; `verification_state(session_id,root,last_event_id,last_edit_at,changed_paths_json)` composite PK; descending-id index. `A:V:31,101–150`. No v0 reader; unknown stamp is not a supported earlier rung.|
|M|Text `'1'` at `telemetry_state.schema_version` (key/value row). `counter_aggregates(period_start,metric_name,hermes_version,dimensions_json,value,packaged_value)` PK first four; `package_outbox(package_id,period_start,period_end,payload_json,created_at,exported_at)`; `A:M:207–257`. No supported predecessor; missing stamp + nonempty ambiguous schema is not proof of v1.|
|D|Three tables, keys, types, defaults exactly `A:D:59–99`; cursors/attempts may be live, empty or stale. No version or prior-shape reader.|
|Y|Four ordinary tables `facts,entities,fact_entities,memory_banks`, three indexes, external FTS5 table and three triggers, `A:Y:17–75`. Known pre-HRR **shape**: otherwise recognizable `facts` lacks `hrr_vector BLOB`. Refuse below-floor by default; on forced, recognized repair only. NULL vectors are normal and not older data.|
|Q|`pending(id INTEGER PRIMARY KEY AUTOINCREMENT,user_id TEXT,session_id TEXT,messages_json TEXT,created_at TEXT,last_error TEXT)`; `A:Q:382–393`. Pending deliveries are not an old shape.|
|X/F/J|For X, SDK upgrade table + account/session blobs, `A:X:1378–1481,1778–1789`; unknown SDK schema floor. Neither selected path nor unreadable key proves age. For F/J read-only fallback/legacy keys were accepted **at** floor (`A:plugins/memory/honcho/cli.py:379–391`; `A:plugins/memory/hindsight/__init__.py:361–387`); no supported release stamp. G/B have no Hermes floor; absent at A. For S/H/K/P/E/N/L use their designated catalogues (§1).|

## 3. Routines

**Conventions for every entry:** Scope H; `datum` is the exact path of its §1 id. A predicate on missing schema is evaluated on a recognized existing datum (or a proved, newly reached durable constructor as expressly indicated), never on arbitrary plugin data. Check for a required missing destination before using `store_reader` for existing schema. Apply to `store` only. Require compatible same-name objects: no opportunistic destructive type repair. Future/unknown stamps: don't down-stamp. `completion` is both persisted marker and verify condition; where it existed at floor it cannot date subsequent releases. `stopped-means-stale: none` for all (no conversion below consults a holder, incl. I). `never-guess: none` and `non-determinism: none` unless overridden. Never enter an event loop, start an adapter, load provider SDKs, mint dummy observations or take over a lease. DDL references include exact PKs, defaults, uniqueness and declaration order; keep unknown columns and unrelated rows. `verified` for all: compared per-tag `git show TAG:owner` SQL literal sets (including multiline strings), ADD declarations, stamp setters, predicates and call sites; §1 census and §4 spec concordance. Former WAL requests use target's filesystem-aware fallback on the real medium, not an unconditional WAL pragma (`0.21.2__0.21.3.md:L65–66`).

**Early declaration boundary.** A mode change is never part of an early declaration; it belongs to the reached opener. A statement the release tolerates is tolerated: a same-named view that makes the tagged `CREATE TABLE IF NOT EXISTS` a no-op is not damage. Keep the view and proceed with independent declarations in tagged order, publishing what the release would publish (e.g. the missing Discord scan table). At most one informational line naming the path/object; this does not waive a later statement's actual failure (e.g. `ALTER TABLE` on a view) or imply that a subsequent live query succeeds. `v1.0.2:hermes_cli/projects_db.py:123–133`; `v1.0.2:plugins/platforms/discord/recovery.py:53–74`.

**OPTIONAL DEPENDENCIES.** `Machine.optional_dependency(target, distribution)` is true/false/unknown for the **target installation**. Only known true admits a dependency-gated start-triggered creation, and only with the additional caller/launch gates; neither a manifest nor an existing store proves importability. API requires `aiohttp.web` (`v1.0.2:gateway/platforms/api_server.py:105–110,623–625`); Discord uses `discord.py` (`v2026.8.13:plugins/platforms/discord/adapter.py:122–128,486–495`; `v1.0.2` same path `:246–256,584–593`), and still needs live readiness for its recovery open. Matrix's setup checks the mautrix-based requirements group (and E2EE requirements when configured), not just an SDK name (`v1.0.2:plugins/platforms/matrix/adapter.py:560–582,591–621`); Matrix stores remain left to the SDK under O08. Do not install dependencies or probe by running Hermes. Class (c) declarations on an existing admitted store do not infer a constructor or require the live dependency.

**Projects registry.** An absent registry is class (b): the live caller chooses a nonblank cwd/session or a Projects/inventory operation, not idle launch (`v2026.8.13:tui_gateway/server.py:5194–5221`; `v0.22.2` same path `:2296–2309`; `v1.0.2` `:1384–1398`, `hermes_cli/web_routers/chat_workspaces.py:45–62`). `projects-open` pulls only fixed tables, path index and nullable columns into an existing admitted registry (kanban §3); no repo discovery, row or default-selection changes, or live VFS policy. The tagged declaration precedes reads (`v2026.8.13:hermes_cli/projects_db.py:155–180`; `v0.22.2` and `v1.0.2` same path `:114–133`).

Additional live Projects paths are explicit CLI, agent-tool selection, and project-linked Kanban creation (`v1.0.2:hermes_cli/projects_cmd.py:94–99`, `tools/project_tools.py:93–99`, `hermes_cli/kanban_db.py:1052–1057`); Projects/config RPC and Dashboard lookup/listing, plus session-local inventory (`v1.0.2:tui_gateway/methods_projects.py:40–45,338–344,408–416`, `tui_gateway/methods_config.py:90–96,116–122`, `plugins/kanban/dashboard/plugin_api.py:1352–1368,1403–1408`, `gateway/session_local_inventory.py:72–76`). A session retry/resume can consult the registry before first input (`v1.0.2:tui_gateway/methods_session.py:270–275,378–381`); none of these paths makes a persisted cwd a request. **Not all readers initialize first:** the final active-membership check opens an existing registry `mode=ro` and selects only `archived` by `id` (`v1.0.2:hermes_cli/projects_db.py:264–285`; caller `gateway/session_local.py:388–393`). Fixed additions in an admitted old registry do not alter that lookup's columns or rows. This is not permission to turn damaged/arbitrary shapes into valid active membership early.

### response-schema

**Startup admission (class (a)).** At a proved gateway boot, model only the reached enabled API adapter constructor in its actual home. Its `aiohttp.web` import success is a target-installation machine fact; unknown or unavailable means no response-store constructor writes and no API payload sweep. An existing database or a package declaration is not proof of importability. Constructor effects precede bind/publication; payload compaction additionally requires successful publication and the authority gates in state-backfills §3. The normal factory returns no adapter if its requirements probe fails: `v2026.8.13:gateway/platforms/api_server.py:80–85,812–814`, `gateway/run.py:14734–14739`; `v0.22.2:gateway/platforms/api_server.py:129–134,690–692`, `gateway/run.py:3321–3322,3340–3350`; `v1.0.2:gateway/platforms/api_server.py:105–110,623–625,1079–1085,1673–1683`, `gateway/run.py:3081–3085,3092–3101`, `gateway/run_startup.py:1264–1272,1344–1348`. Do not treat a multiplex roster as a set of constructors: the primary opens its own store, while a distinct request-profile store can be created by the live request. An in-memory fallback is not a durable open (`v1.0.2:gateway/platforms/api_server_response_store.py:57–70`).

Through 0.23.5 `aiohttp` is not a base dependency (the messaging and Slack extras include it; `v0.23.5:pyproject.toml:19–225,270–280`). From 0.23.6 it is a direct base dependency **only on Python ≥3.14** (`v0.23.6:pyproject.toml:118–123`; `v1.0.2:pyproject.toml:121–126`); older Python can still have it through extras. Never import Hermes or assume the upgrade interpreter’s package proves the target’s capability.

Fresh branch (FRESH.md §3, Other store opens): On the configured adapter’s actual response constructor, initialize an absent store in its routed home with the same DDL. Never invent requests.
- Datum / trigger: R / API-store open. Introduced before 0.20.0; last carried 1.0.2. Needed: the configured response constructor has no file, or a required object or additive column is missing. Completion: all exist; later superset valid.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.22.2|Responses and conversations only; `A:gateway/platforms/api_server.py:780–813`.|
|0.22.1|1.0.2|Also three identity tables, three nullable columns and two indexes; `v0.22.1:R:39–77`.|

1. Execute base two IF NOT EXISTS declarations (§2). Then `response_keys(request_key TEXT PRIMARY KEY,fingerprint TEXT NOT NULL,created_at INTEGER NOT NULL)`, `response_admissions(request_key TEXT PRIMARY KEY,admission_id TEXT NOT NULL)` and `response_output_order(request_key TEXT NOT NULL,item_id TEXT NOT NULL,output_index INTEGER NOT NULL,PRIMARY KEY(request_key,item_id),UNIQUE(request_key,output_index))`.
2. ADD missing `model_json TEXT`, `settled_at REAL`, `response_id TEXT` to keys, then `response_keys_settled` on `settled_at`, `response_keys_response` on `response_id`. Never infer a fingerprint, model, order or identity from a cached body. Order before both settlement steps. Fixture: floor R with body/conversation; old variant no-op; new creates empty identity tables; existing minimal key gains three NULLs. New objects prove 0.22.1+. Absorbs `0.22.2__0.22.1.stores.md:L118–122` plus R entries in concordance.

### response-replay-settlement
- Datum / trigger: R / open after response-schema, **before** admission settlement. Introduced 0.22.1; last carried 1.0.2. Needed: some `response_keys.settled_at IS NULL` with `responses.response_id=request_key` and `json_extract(CASE WHEN json_valid(data) THEN data END,'$.response') IS NOT NULL`. Completion: none satisfy this join; no inferred key for an orphan body.

|First|Last|Behaviour / source|
|---|---|---|
|0.22.1|1.0.2|Settle from surviving replay before considering canon; `v0.22.1:R:78–83,126–133`; final `Z:R:157–163`.|

1. Execute target `_mark_settled('1',())`, with one `time.time()` value for qualifying rows; set `response_id` to `json_extract(...,'$.response.id')` even if NULL. No requirement for `idem:` prefix here, no truthiness test on `response`, no touching `accessed_at`.
2. Marker: qualified keys now have non-NULL timestamp; structural release marker is settlement columns. Fixture: equal-key `{"response":{"id":"a"}}` → `(now,'a')`, `{"response":{}}` → `(now,NULL)`, `{"response":null}`, broken JSON, missing body unchanged. Already-settled unchanged. Non-determinism: compare timestamp within the run interval, not exact. Absorbs `0.22.2__0.22.1.stores.md:L123`, `0.22.1__0.22.3.stores.md:L127`.

### response-admission-settlement

Left for Hermes (O02): Keep queued identity, admission and tombstone evidence. Reopen can settle once terminal; without proof leave unsettled.
- Datum / trigger: R / open after replay and same-home S authority work. Introduced 0.22.1; last carried 1.0.2. Needed: still-unsettled key in the admission map **proved** terminal by same-home S. Completion: no such key remains. Not every null-settled key is work.

|First|Last|Behaviour / source|
|---|---|---|
|0.22.1|1.0.2|Same reader semantics even after persistence extraction; `v0.22.1:R:135–177`; `Z:R:165–199`, `Z:persistence/sqlite/authority/_admission_owner.py:341–354`.|

1. Build `dict(SELECT a.admission_id,k.request_key FROM response_keys k JOIN response_admissions a ON a.request_key=k.request_key WHERE k.settled_at IS NULL)` as target does. In batches of 500 read both `session_admissions` terminal IDs (`status='terminal'`) and `state_meta` keys `gateway.terminal_admission.v1.`+id (existence only). Missing S or read failure yields **no proof**; don't apply a partial batch on error. Use overlay not launch user's DB.
2. Open pass has `at=None`: `settled_at=COALESCE(?,created_at)`, `response_id=COALESCE(response_id,?)` where request_key matches and settled_at NULL. Fallback ID = `'resp_'+sha256(request_key.encode()).hexdigest()[:28]` (`v0.22.1:gateway/platforms/api_server_response_identity.py:12–15`). Later live recheck with wall clock before retention is not a second conversion. Never guess terminality from pid/age/another profile. Marker as above. Fixture: same-home live terminal and tombstone each settle at **key creation**, preserve non-NULL id; queued/missing/nonmatching home stay NULL. Absorbs `0.22.2__0.22.1.stores.md:L123`, `0.22.3__0.22.4.md:L178`, `0.22.4__0.22.5.md:L158`, `0.22.5__0.22.6.stores.md:L116`.

**Retention in the reached constructor (O01).** Through 0.22.2 in DATA order the constructor does not evict; `put` alone enforces the body bound on write, deleting mapped conversations with the chosen oldest bodies (`v2026.8.13:gateway/platforms/api_server.py:915–942`; `v0.22.2` same path `:699–722,753–768`). From 0.22.1 the constructor runs both retention bounds immediately after replay and terminal settlement, **before** connect. This is class (a) within the same proved durable constructor, including an otherwise fully declared over-bound store; not a new unconditional sweep. Compute the body excess against `max_size` (stock 100). Select the exact tagged `ORDER BY accessed_at ASC LIMIT excess` (no invented tie-breaker), delete conversation mappings to those IDs and then the bodies. Run the tagged terminal settlement again, then count settled identities only, against `max_identities or 10 * max_size` (stock 1000). Delete the oldest excess by `settled_at,rowid` from derivative tables and matching replay bodies, and keys last; the excess branch also removes orphan output-order/admission mappings. Commit the tagged group and finish owner-only permissions. Do not remove unsettled keys by age/count, invent terminal proof, edit the canonical authority or rerun a retention loop because the declaration is already present. If the constructor is unproved, preserve everything. Live-only request writes, corrupt-body handling and request-profile opens stay with Hermes. Sources: `v0.22.1:gateway/platforms/api_server.py:1144–1152`, `api_server_response_store.py:14–16,78–85,179–212`; `v1.0.2:gateway/platforms/api_server_response_store.py:16–18,92–99,201–234`.

### runs-idempotency-schema

Fresh branch (FRESH.md §3, Other store opens): Proved enabled API construction under the same dependency/launch gate as responses can reach the durable store factory **before bind** (`v2026.8.31:gateway/platforms/api_server.py:1559–1561`; `v0.22.2` same path `:1225`, `api_server_runs.py:211–214`; `v1.0.2:gateway/platforms/api_server.py:1085`, `api_server_runs.py:298–301`). No successful publication is required for this constructor. `v1.0.2:tui_gateway/methods_groups.py:170–177` is a distinct live group RPC, never a seed. Existing admitted ledger: class (c) fixed DDL only; no request, write policy, or identity selection.
- Datum / trigger: I / API adapter construction. Introduced 0.21.0; last carried 1.0.2. Needed: existing ledger, or durable API constructor demonstrably reached and ledger absent; missing table, one of four ADDs or unique index. Missing unrelated profile DB does not start a migration.

The first constructor/index target is 0.21.0. Its factory checks requirements before construction (`v2026.8.31:gateway/run.py:17430–17437`). The request-selected group opener is also present at 0.21.0 and 0.22.2 (`v2026.8.31:tui_gateway/methods_groups.py:186–191`; `v0.22.2` same path `:149–153`). Live HTTP status, retention, lookup/reserve and room-grant outcomes likewise require request/run data (`v1.0.2:gateway/platforms/api_server_runs.py:511–524,855–857,896–899,1260–1263`, `api_server_room_grants.py:301–305`); no inferred reservation, refresh or cleanup.

Damaged input (O18): the release handles duplicate run IDs by failing the unique `run_idempotency_run_id` creation without choosing a winner. The constructor starts no explicit transaction before these DDL statements, so each successful ADD remains committed under the SQLite driver's default transaction control; the final `commit()` is after the index and is not reached on failure. See `v2026.8.31:gateway/platforms/api_server_run_idempotency.py:42–56,72–98`; `v1.0.2` same path `:76–91,107–115`, `sqlite_support.py:861–874`; the tool applies the target rule: Retain and publish the tagged committed prefix of a reached declaration; preserve both rows, stop at the index failure and report the store and `run_idempotency_run_id` as scoped damage. No §4 notice. Do not run the later chmod on a failed constructor. If engine publication cannot preserve that prefix, report the blocker; do not silently discard it or claim successful migration.

|First|Last|Behaviour / source|
|---|---|---|
|0.21.0|1.0.2|One table, four ADDs, one unique index throughout; `v2026.8.31:I:34–115`, `Z:I:35–40,89–115`.|

1. Create `run_idempotency` (exact DDL there; scope/idempotency_key composite PK; fingerprint, run_id, status_json, created_at, updated_at required). Inspect table_info. In order add `owner_pid INTEGER NOT NULL DEFAULT 0`, `owner_started INTEGER NOT NULL DEFAULT 0`, `retention_until REAL NOT NULL DEFAULT 0`, `acknowledged_at REAL`.
2. Create unique `run_idempotency_run_id` on `(run_id)`, commit. Duplicate run IDs are an error, **not** permission to choose a winner. No migration from R, status refresh, TTL change or process probe. From 0.21.0 the successful durable constructor tightens existing main/WAL/SHM to 0600 best-effort after the index and commit, even when schema is already complete. Only do this under the proved constructor (selected launch, effective adapter enable and target dependency known true); class (c) DDL leaves mode as-is. No chmod after index failure or for absent sidecars. `v2026.8.31:gateway/platforms/api_server_run_idempotency.py:93–115`; `v1.0.2` same path `:111–125`. Completion checks schema and, when the constructor is reached, its mode work separately. Fixture: row predating four additions → `(0,0,0.0,NULL)` with unchanged JSON, timestamps; another declaration-only run with canonical schema is a no-op. Independent of R. Absorbs `0.20.6__0.21.0.stores.md:L85–91`, `0.21.2__0.21.3.md:L65`.

- Absorbs: `0.22.1__0.22.3.stores.md:L118`; `0.22.2__0.22.1.stores.md:L109`; `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L124`.

### verification-schema

Left for Hermes (O04): Preserve the gated store or its absence. Disabled verification or denied hosted artifacts may skip opening it, and real permitted use initializes schema and reads prior events.

Fresh branch (FRESH.md §3, Other store opens): On a permitted first ledger open create parents under target permissions and seed meta schema_version 1. Apply the ledger and hosted artifact gates; do not run verification or activate plugins.
- Datum / trigger: V / class (b), actual permitted verification use; no offline write or ledger open, even on recognized existing data. The generic pre-update snapshot can separately open an existing ledger read-only without executing these declarations (WRITERS §2). No notice.

Three tagged live witnesses: foreground terminal result is classified then recorded (`v2026.8.13:tools/terminal_tool.py:3464–3472`, `agent/verification_evidence.py:461–480`); completed explicit `hermes verify` records an event after the ledger gate (`v0.22.1:hermes_cli/verify_cmd.py:91–96`, `agent/verification_evidence.py:466–492`); `verification.status` requests cwd/session scope, then the permitted status branch opens the ledger (`v1.0.2:tui_gateway/methods_session.py:495–506`, `agent/verification_evidence.py:765–787`). A status request need not follow a message but is not idle boot.

Long jump: no schema rung; 1.0.2 declares and reads the 0.20.0 shape (`v2026.8.3:agent/verification_evidence.py:31,101–150`; `v1.0.2` same path `:27,59–94,149–156`). The 0.21.3 edge moves connection policy (same 5000 ms busy timeout) into the shared opener (`v2026.9.14:agent/verification_evidence.py:124`, `hermes_cli/sqlite_util.py:22–24,42–63`). The 0.21.6 edge adds a live UPDATE of other same-root sessions after a full passing verify and same-root fallback queries on existing columns (`v0.21.6:agent/verification_evidence.py:514–522,566–628`); a later reader can therefore derive a different status from the same old rows, without an intermediate rewrite. The version-1 stamp is a same-value REPLACE on every reached open, not a rung (`v2026.8.13:agent/verification_evidence.py:146–150`; `v1.0.2` same path `:149–156`).

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.21.1|Base open; `A:V:101–150`.|
|0.21.2|0.23.1|Same schema, entry points skip even reading/creating when verify-on-stop off (`v2026.9.11:V:114–129`).|
|0.23.2|1.0.2|Also hosted tool-host-artifacts permission; not an extra schema version. `v0.23.2:V:127–134`; `Z:V:57–94,149–156`.|

1. **Release behaviour only:** Declare `meta`, `verification_events`, `verification_state`, `idx_verification_events_session_root ON verification_events(session_id,root,id DESC)` in order. `INSERT OR REPLACE INTO meta(key,value) VALUES ('schema_version','1')`. Do not invent evidence or modify `changed_paths_json`.
2. For a live/forced reference test only: reached partial ledger with an event, no index/missing stamp → exactly restored index and `'1'`, event unchanged. Disabled/hosted restricted operation does not initialize an unused file. Unknown live host permission: no invented host events. Stamp proves shape only. Absorbs `0.20.0__0.20.1.stores.md:L105,L186` and V concordance.

- Absorbs: `0.22.1__0.22.3.stores.md:L118`; `0.22.2__0.22.1.stores.md:L109`; `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L124`.

### discord-recovery-schema

Left for Hermes (O08): Leave the separate Matrix database, account and device untouched. Its SDK tries current then legacy keys and writes sessions before account. Unknown keys can retry and no core recovery step consumes these records.

Fresh branch: Leave absent offline. The enabled missed-message probe runs after live Discord `on_ready`, and opens before deciding the channel list is empty; transport/SDK/config facts alone do not prove readiness (`v2026.8.13:plugins/platforms/discord/adapter.py:1378–1391,2557–2574`; `v0.22.2` same path `:1550–1560,2532–2542`; `v1.0.2` `:1452–1457,2449–2467`).
- Datum / trigger: D / live recovery or message use. Existing admitted ledger gets the three fixed declarations only (class (c)); the opener declares before its callback query (`v0.22.2:plugins/platforms/discord/recovery.py:35–75`; `v1.0.2` same path `:25–74`). No live replays, retention, journal/permission work on that declaration-only branch.

The adapter constructor only allocates the wrapper (`v2026.8.13:plugins/platforms/discord/adapter.py:1144–1146`; `v0.22.2` same path `:1372–1374`; `v1.0.2` `:1274–1278`). The live recovery scan and message/result paths supply actual channel/message IDs, status and outcome, not a stored startup proxy (`v1.0.2` same path `:2635–2663,2738–2756,2770–2781`). **No recovery-ledger creation or mode change offline**, even with a proved launch and an enabled adapter: the first real call needs live readiness or traffic. Its best-effort `chmod(0600)` of the main file occurs after first initialization and before the callback (`v2026.8.13:plugins/platforms/discord/recovery.py:39–47`; `v1.0.2` same path `:39–45`). Class (c) applies only the three fixed declarations on an existing admitted ledger, keeping other statements when the tag tolerates a view. Use the target's exact CREATE text (early cursor literal `v2026.8.13:plugins/platforms/discord/recovery.py:93–99`), not a normalized later script.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|1.0.2|Identical named tables and defaults; `A:D:55–99`, `Z:D:55–74`.|

1. Create `discord_messages`, `discord_recovery_scans`, `discord_recovery_cursors` with exact DDL at floor pointer. No ALTERs, explicit secondary indexes, enforced scan-result transition or cursor reset. Do not copy adjacent cutoff DELETEs.
2. Fixture: floor D with a historic message, absent cursors → empty cursor table, message unchanged; existing 3 tables with zero rows → no work. Marker is shape only. Absorbs `0.20.0__0.20.1.stores.md:L189` and D concordance.

- Absorbs: `0.22.1__0.22.3.stores.md:L118`; `0.22.2__0.22.1.stores.md:L109`; `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L124`.

### holographic-schema
- Datum / trigger: Y / first provider-store open. Introduced before 0.20.0; last carried **0.21.6**. Next release removes bundled reader/DDL, leaves file alone; a catalog install is separate. Needed: present recognized store at a determined home-relative path missing any declared object or `facts.hrr_vector`; respect below-floor gate in §2. Completion: all objects and BLOB column, regardless of vector values.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.21.6|Same declaration + pre-HRR ADD; `A:Y:17–75,163–182`; `v0.21.6:Y:126–134`.|

1. Execute `_SCHEMA` in order: `facts`, `entities`, `fact_entities`, indexes `idx_facts_trust,idx_facts_category,idx_entities_name`, external-content `facts_fts` (content=facts, content_rowid=fact_id; content,tags), `facts_ai,facts_ad,facts_au`, `memory_banks`. Preserve supplied extra fields.
2. Read table_info(facts); iff absent add `hrr_vector BLOB`. **No** FTS rebuild, synthetic HRR, numpy, bank re-encoding or UPDATE to existing facts. Fixture: recognized pre-HRR with fact_id=7/custom text; normal preflight refuses older shape, forced recognized repair keeps id/text and new NULL vector; existing vector bytes retained. Test missing trigger independently. Never guess external db_path or identity shard; owe unresolved provider storage. Absorbs `0.20.0__0.20.1.stores.md:L190`, `0.21.2__0.21.3.md:L65`, `0.21.5__0.21.6.stores.md:L146`; removed by `git diff --name-status v0.21.6 v0.21.7 -- plugins/memory/holographic`.

### retaindb-queue-schema
- Datum / trigger: Q / configured provider queue open. Introduced before 0.20.0; last carried **0.23.5**. From 0.23.6 no bundled bootstrap or replay; no new DB, conversion, deletion or success acknowledgement by core. Needed: reached Q without `pending`; no reason to create a queue in an inactive home. Completion/marker: unversioned table exists.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.23.5|IF NOT EXISTS only; `A:Q:367–393`; `v0.23.5:Q:184–199`.|

1. Execute the `pending` DDL in §2; do not start a worker, parse payloads, change retries or drain backlog. No prerequisite; before any online replay. Fixture: confirmed queue initialization → empty `pending`; existing 201 rows (including invalid JSON) → **all untouched**. Never guess delivery success. Absorbs `0.20.0__0.20.1.stores.md:L191`, `0.23.5__0.23.6.stores.md:L74` and Q concordance.

### metrics-counter-resource-key
- Datum / trigger: M / open. Introduced 0.20.1; last carried 1.0.2. Needed: `telemetry_state['schema_version']='1'` with recognizable v1 counter layout (§2). Completion: v2 counter PK + stamp `'2'`, no `_v1` temp table. Stamp alone cannot validate a partial broken copy.

**Reader-neutral carry guard.** In declaration-only mode leave the store entirely unchanged (no damage report) if an undeclared trigger can observe a write to a table in the carry/stamp, or a view, trigger or foreign key refers to the counter table the tagged rebuild renames/drops. Do not assume that unchanged logical counter values prove observer neutrality. On a proved reached start, use the literal target opener once, including its stamp and any resulting user triggers. The final release still runs v1 carry when it reads stamp `1` (`v1.0.2:hermes_cli/observability/shared_metrics.py:105–119,547–582`); no intermediate release is needed to reach it.

|First|Last|Behaviour / source|
|---|---|---|
|0.20.1|1.0.2|Single 1→2 rung; no later numbered send/consent/compaction rung. `v2026.8.13:M:300–399`; `Z:M:104–119,547–582`.|

1. In one transaction ensure/read state table; if stamp `1` rename `counter_aggregates` to `counter_aggregates_v1`, create v2 (exact `Z:M:58–74`). Copy one-for-one `period_start,metric_name,hermes_version,'unknown','unknown','unknown',dimensions_json,value,packaged_value` to fields of same names with `os_family,architecture,install_method` inserted **before dimensions_json**. PK first seven; the six carried fields are `period_start,metric_name,hermes_version,dimensions_json,value,packaged_value`. Undeclared columns of the rebuilt counter table are dropped; do not reserialize dimensions, consult the local machine or group rows. Actual rebuild witnesses: `v2026.8.13:hermes_cli/observability/shared_metrics.py:376–408`; `v0.22.2` same path `:104–118,503–520`; `v1.0.2` `:105–119,547–564`.
2. Drop v1 table. Then perform target declarative ensure below; upsert text stamp `2` after successful DDL (no intermediate committed v2 on failed copy). Unknown non-NULL stamp: target raises; don't try to heal. No new install_id, package or consent. Fixture: row `(day,m,v,'{}',9,4)` has same counters/JSON and exactly three `'unknown'`; empty v1 becomes empty v2; v2 with real resource unchanged; conflict or inconsistent input cannot commit the rename alone. Absorbs `0.20.0__0.20.1.stores.md:L46–54`, `0.22.0__0.22.2.md:L134`, `0.22.1__0.22.3.stores.md:L143`.

- Absorbs: `0.22.2__0.22.1.stores.md:L109`; `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L124`.

### metrics-schema

Fresh branch (FRESH.md §3, Other store opens): From 0.21.6 a process-start worker reaches the install consent probe before claiming any receipt. Prove the launch (root gateway for the modeled offline startup), the pending installs directory, collection and Relay instrumentation gates, and effective send enabled: collection off exits, collection on/send off returns true without this DB open. With sending on, the probe constructs the store before querying the consent window and before reading any receipt. Reproduce this declaration only, not a consent row, PID marker, claim, latch, sender or export. Existing admitted stores use class (c) fixed DDL and v1 carry. `v0.21.6:hermes_cli/observability/shared_metrics_process.py:88–125,218–220`, `shared_metrics_install_run.py:106–130,153–169`; `v0.22.2:hermes_cli/observability/shared_metrics_install_run.py:156–195`; `v1.0.2:hermes_cli/observability/shared_metrics_process.py:135–171,265–267`, `shared_metrics_install_run.py:105–131,156–198`. Actual receipt emission may also be reached by that live startup worker after receipt validation and consent; it is not the probe or an offline declaration.
- Datum / trigger: M / constructor after v1 rung when applicable. Introduced before 0.20.0; last carried 1.0.2. Needed: missing store on a reached constructor or recognized M missing object, ADD column or current stamp; skip objects superseded by later PK. No backfill based on actual sending history. Completion: target DDL and valid stamp.

**Startup and other live opener inventory.** Only the pending-install consent probe above is modeled offline; use the tag's raw, profile-owned collection/send policy, not managed consent inference (`v1.0.2:hermes_cli/observability/relay_shared_metrics.py:1389–1407`, `shared_metrics_install_run.py:105–131`). Keep every other opener below live. Do not synthesize any counter, receipt, claim, process marker, latch or clock value. Persisted evidence is necessary where listed, not proof of all runtime effects.

|Opener|Stored evidence and remaining live boundary|Tagged source|
|---|---|---|
|Pending install probe|Proved launch/home, raw collection and effective raw send-on, present pending-installs directory, and the reached Relay gate. Before reading or claiming a specific receipt; send-off does not open on this branch. Live emitted receipts still need validation, consent and a real claim/save.|`v1.0.2:hermes_cli/observability/shared_metrics_process.py:265–267`, `shared_metrics_install_run.py:105–131,156–198`|
|Process-marker recovery|Raw collection and candidate `process_markers` record. The reporter skips its own marker and live running owners/claimers; actual PID/start liveness, claim winner, eligible mark and save are live.|`v1.0.2:hermes_cli/observability/shared_metrics_process.py:44–45,188–211,239–258`, `shared_metrics_events.py:34–40`, `relay_shared_metrics.py:1585–1592`|
|Parked update recovery|Raw collection, valid pending update receipt and lack of completed latch are possible input. Winning file and update-ID claims and eligible derived records/saves are live; separate from the current updater's finalization or refusal, which can park data instead of emitting.|`v1.0.2:hermes_cli/observability/shared_metrics_process.py:259–263`, `shared_metrics_update.py:357–389,391–420`, `hermes_cli/update_receipt.py:791–805,1020–1034`|
|Abandoned setup recovery|Candidate `provider_setup_markers` entry; validity, age, live owner/claimer, winning claim and actual mark admission are separate checks. No send-consent-window prerequisite like the install probe.|`v1.0.2:hermes_cli/observability/shared_metrics_process.py:259–263`, `shared_metrics_setup.py:66–67,132–139,197–240`|
|Gateway ready and first CLI prompt|Selected launch and raw collection can be proved; actual readiness/first render, in-place relaunch veto, first process claim and measured latency cannot be inferred from a stored status. Not a message-selected trigger, but not modeled offline.|`v0.22.2:gateway/run_startup.py:1660–1663`; `v1.0.2` same path `:1744–1755`, `cli.py:1450–1455`, `hermes_cli/observability/shared_metrics_startup.py:87–128`|
|First lifecycle hook|Existing metrics DB or effective send can qualify independently of collection; actual hook delivery reaches reconciliation even before the opted-out hook filter. No offline consent rewrite.|`v0.22.2:hermes_cli/observability/relay_shared_metrics.py:1369–1399`; `v1.0.2` same path `:1417–1463`|
|Event/action-selected runtime|Raw collection/profile policy is stored; session Relay hook, attended turn (including root aggregate), Desktop report and setup action are live selections, not generic boot.|`v2026.8.13:hermes_cli/observability/relay_shared_metrics.py:1161–1175,1254–1266`; `v1.0.2` same path `:266–274,1673–1689`, `shared_metrics_engagement.py:109–123,165–172`, `shared_metrics_desktop.py:107–110`, `hermes_cli/setup.py:573–574`|

|First|Last|Behaviour / source|
|---|---|---|
|0.20.0|0.20.0|State, v1 counters, outbox, stamp 1; `A:M:197–257`.|
|0.20.1|0.21.0|Use v2 counters and stamp 2; same outbox. `v2026.8.13:M:300–375`.|
|0.21.1|1.0.2|Add seven outbox columns and two consent tables, still stamp 2. `v2026.9.7:M:41–141,323–360`; `Z:M:52–103,138–155,547–582`.|

1. Ensure `telemetry_state(key TEXT PRIMARY KEY,value TEXT NOT NULL)`; validate stamp before creating anything else. After rung, ensure `counter_aggregates`, `package_outbox` (fields §2); compare table_info and add `sent_at TEXT,send_state TEXT,send_attempts INTEGER NOT NULL DEFAULT 0,next_attempt_at TEXT,last_error TEXT,sent_install_id TEXT,claim_token TEXT` in order.
2. Create `send_consent_windows(opened_at TEXT NOT NULL,last_confirmed_at TEXT NOT NULL,closed_at TEXT)` and `consent_marks(name TEXT PRIMARY KEY CHECK(name IN ('obs','data')),stamp TEXT NOT NULL)`, then upsert `'schema_version'` using the exact target SQL with the explicit `telemetry_state(key, value)` column list, not a positional `VALUES` over the whole table. Preserve exact CREATE text (including early counter PK formatting). A reached opener executes the literal UPSERT even if the value is unchanged; declaration-only work does not replay arbitrary trigger effects or invent a same-value refresh. `v2026.8.13:hermes_cli/observability/shared_metrics.py:340–346,363–371`; `v1.0.2` same path `:578–582`. Do not populate intervals/marks, infer consent, rewrite packages or force WAL. Stamp absent with existing v1 PK is ambiguous: don't falsely stamp 2.
3. Fixtures: empty recognized M → target schema; v2 package with body and existing install_id → attempts=0, six new NULLs, both consent tables empty, other values identical; preserve already claimed token on partial upgrade. Markers: v2 PK at 0.20.1+, send columns/consent tables at 0.21.1+. Absorbs `0.21.0__0.21.1.otherstores.md:L74`, `0.21.2__0.21.3.md:L65` plus M concordance.

- Absorbs: `0.22.2__0.22.1.stores.md:L109`; `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L124`.

### metrics-exported-body-compaction
- Datum / trigger: M / progressive export-and-prune pass, **not** schema open. Introduced 0.21.6; last carried 1.0.2. Needed: `SELECT 1 FROM package_outbox WHERE exported_at IS NOT NULL AND send_state IN ('sent','rejected') AND payload_json != '' LIMIT 1`. Completion: zero qualifying rows.

|First|Last|Behaviour / source|
|---|---|---|
|0.21.6|1.0.2|Age-independent rewrite of duplicate body; `v0.21.6:M:447–459,704–711`; `Z:M:786–793`.|

1. After metrics-schema execute `UPDATE package_outbox SET payload_json=''` with precisely the predicate above (without LIMIT). No check for copied outbox file in Hermes; don't fabricate file if missing. Keep receipts, timestamps and rows. Distinct from deletion of expired history.
2. Fixture: new export marked sent or rejected loses body; pending, exported_at NULL and already-empty rows unchanged. Old export with vanished file: surface the possible loss of the only body before destructive work (DESIGN §5 rule 7); retain transaction backup. No date/consent test. Shape marker: terminal exported row with empty body consistent with compaction, not alone a conclusive version stamp for arbitrary input. Absorbs `0.21.5__0.21.6.stores.md:L60–66`.

### metrics-daily-latch-keys
- Datum / trigger: M / first daily-counter write per dimension set. Introduced 1.0.0; last carried 1.0.2. Needed: existing **unsuffixed** old base recognized by floor-of-change caller/contract, not all `daily_once:%`. Completion: old base removed, retained day represented exactly once.

|First|Last|Behaviour / source|
|---|---|---|
|1.0.0|1.0.2|Carry old day into base@day; `v1.0.0:M:352–386`; source callers `v0.23.6:hermes_cli/observability/shared_metrics_subscriber.py:134`, `v0.23.6:hermes_cli/observability/shared_metrics_desktop.py:285`.|

1. After M schema enumerate present `daily_once:<metric>:<compact JSON dimensions excluding surface>`; parse the **whole** JSON suffix: `@` inside a JSON string isn't a date delimiter. Match old caller's metric/validated dimensions (feature disabled, desktop feature use); do not infer missing bases or turn unrelated telemetry_state entries into dates. For malformed or unrecognized historical keys, preserve/report.
2. For each recognized base, copy the exact INSERT OR IGNORE SELECT and DELETE at `Z:M:369–377`: destination `base || '@' || value` gets old value; existing destination wins. Delete old base, and that base's dated entries in the lexical range `(base+'@',base+'@\uffff')` with `value < (UTC_today-30 days).isoformat()`. No insertion of today's latch, no metrics counted merely for migrating. Non-determinism: freeze UTC date for comparison. Fixture: in-window old day → new key/same day, expired day → neither; collision → existing value survives unless pruned, other bases untouched. Presence of genuine suffixed day proves 1.0.0+; absence proves nothing. Absorbs `0.23.6__1.0.0.stores.md:L72–77,L187`.

## 4. Order within the area

Independent surfaces have no shared startup clock. One valid linear extension: **API open** `response-schema` → `response-replay-settlement` → `response-admission-settlement` (same-home S authority ready) → `runs-idempotency-schema`; **ledger/platform open** `verification-schema` → `discord-recovery-schema`; **provider open** (historical) `holographic-schema` → `retaindb-queue-schema`; **telemetry open** `metrics-counter-resource-key` → `metrics-schema`; **telemetry activity** `metrics-exported-body-compaction` → `metrics-daily-latch-keys`. In the constructor the state table must exist before testing the v1 rung; the final v2 stamp is part of the same transactional schema ensure. The outer migration stages both, verifies only after both. Omit steps not in §5. No release reorders replay vs canonical settlement; independent surfaces need not run in this chosen order. Tagged call sites are in each variant table.

**Absorbs concordance** (additional per-pair carried/open entries; same named datum maps to its §3 subsection(s), operational parts to §6). Prefix is the spec filename under `docs/research/`; comma-separated L numbers on a line are individual source entries:

- `0.20.0__0.20.1.stores.md:L102,L104,L105,L107–109`; `0.20.1__0.20.2.stores.md:L111–112,L115–119`; `0.20.2__0.20.3.md:L135–137,L141–142`; `0.20.3__0.20.4.md:L142–144,L148–149`; `0.20.4__0.20.5.md:L106–109,L112–113`; `0.20.5__0.20.6.stores.md:L107–110,L114–115`.
- `0.20.6__0.21.0.stores.md:L157–158,L162–166`; `0.21.0__0.21.1.otherstores.md:L111–113,L127–128,L132–134`; `0.21.1__0.21.2.md:L168–170,L175–179`; `0.21.2__0.21.3.md:L149–151,L156–160`; `0.21.3__0.21.4.stores.md:L145–152`; `0.21.4__0.21.5.md:L81,L152–154,L159–163`; `0.21.5__0.21.6.files.md:L78`; `0.21.5__0.21.6.stores.md:L134–136,L143–147`; `0.21.6__0.21.7.md:L113–115,L120–122`; `0.21.7__0.22.0.md:L130–132,L137–139`.
- `0.22.0__0.22.2.md:L128,L132,L134,L138`; `0.22.2__0.22.1.stores.md:L114–116,L118–124,L146`; `0.22.1__0.22.3.stores.md:L122–123,L127,L143`; `0.22.3__0.22.4.md:L173,L175–176,L178,L182–183`; `0.22.4__0.22.5.md:L144–147,L158`; `0.22.5__0.22.6.stores.md:L116,L120–121,L129–131,L151`.
- `0.23.0__0.23.1.stores.md:L129`; `0.23.4__0.23.5.md:L140–143,L148`; `0.23.5__0.23.6.stores.md:L74,L146–149,L155–156`; `0.23.6__1.0.0.stores.md:L159–163,L169–171,L187`; `1.0.0__1.0.1.stores.md:L122–126,L131–133`; `1.0.1__1.0.2.md:L232–240`. Membership follows **target code** even when a short spec omits a carried step.

Cross-area prerequisites (base = target state declarations before their deferred indexes; a dependency never authorizes creating an unused store):

|Consumer|Input|Phase / condition|
|---|---|---|
|verification-schema|config: `agent.verify_on_stop` and env override|After effective home config/env are determined where the gate applies; an absent store does not prove enabled. `v2026.9.11:agent/verification_evidence.py:110–129`; `v2026.9.11:agent/verification_stop.py:50–70`.|
|response-admission-settlement|same-home S authority: session_admissions and state_meta tombstones|base, then response-schema and response-replay-settlement; no traversal to root shared-state.db. No terminal proof → leave unsettled. `v1.0.2:gateway/platforms/api_server_response_store.py:157–199`; `v1.0.2:persistence/sqlite/authority/_admission_owner.py:341–354`.|

## 5. Membership table

|Routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|response-schema|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|
|response-replay-settlement|||||||||||||||||0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|
|response-admission-settlement|||||||||||||||||0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|
|runs-idempotency-schema|||||||0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|
|verification-schema|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|discord-recovery-schema|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|holographic-schema|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0||||||||||||||||||||
|retaindb-queue-schema|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|||||
|metrics-counter-resource-key|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|
|metrics-schema|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|
|metrics-exported-body-compaction|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|metrics-daily-latch-keys||||||||||||||||||||||||||||||1.0.0|1.0.0|1.0.0|

## 6. Left to Hermes

Each row states class, terminal-release availability/oldest-input acceptance, dependency and verdict. An owed message is conditional on actual local evidence; when a provider disappears, **absence of a bundled implementation is not proof the successor handles any old shape**. Never send old contents as part of a notice.

|Operation / class|1.0.2 and consequence if deferred|Verdict|
|---|---|---|
|R body and settled-identity bounds / corrupt-body handling|From 0.22.1 bound enforcement is part of the proved constructor (O01); through 0.22.2 body retention runs on `put`, not on open. Request-only retention and corrupt-body handling remain live; no generalized offline pruning.|constructor only; otherwise leave|
|R settle historical replay + canonical orphan — mixed in-flight/open reconciliation|Still accepts unsettled rows, `Z:R:92–97,157–199`. Without backfill known terminal identities remain indefinitely unsettled and eviction/deletion makes wrong decisions. Pull deterministic parts only; unresolved queued admissions remain operational.|pull in: `response-replay-settlement`, `response-admission-settlement`|
|I ownership, replay/ack/expiry/prune — in-flight + retention|`Z:I:139–161,200–254` still reads legacy owners after ADD defaults; none required to convert DDL. Stopped is not a fabricated API result.|leave|
|V record/classify/verify — runtime evidence|`Z:V:127–150`/`git grep -n '_ledger_enabled()' v1.0.2 -- agent/verification_evidence.py`; old events readable; no conversion requires new observations.|leave|
|D recovery scans/dispatch/cursors and age cutoff — recovery/retention|`Z:D:55–94` and `git grep -n 'discord_recovery_scans' v1.0.2 -- plugins/platforms/discord`; old messages accepted; real platform needed to discover/reply, not needed by schema.|leave|
|M packaging/export/consent observation, sending, retry, lease and expiry — runtime/retention|`Z:M:489–505,584–595,763–809`; `git grep -n 'claim_token' v1.0.2 -- hermes_cli/observability/shared_metrics_sender.py`. Same old rows after §3; body removal only for terminal exported rows. No send, install-id allocation, age-only deletions, consent windows, backoff or observations needed by §3.|leave|
|M duplicate body originally inside retention — representation conversion|`Z:M:786–793` still accepts qualifying records of any age. Deferring leaves a duplicate body contrary to target even when no row expires.|pull in: `metrics-exported-body-compaction`|
|X choose storage directory — compatibility read|`Z:X:639–647`, `Z:hermes_constants.py:711–723`; both paths still accepted; populated old wins even if new exists. Do not move one onto the other.|leave|
|X mautrix DDL, pickle-key migration, pre-SQLite pickle cleanup — needs plugins/keys|`Z:X:831–894,1032–1056`; accepts legacy `acct_id:default`, `acct_id` after current-key read fails; try sessions first, skip NULL/already-readable/unreadable blobs, then put account as commit marker; no known key → false/retry; E2EE may not work. `crypto_store.pickle` is **unlinked**, not deserialized into crypto.db. Never delete or claim repickle offline. No §3 dependency.|See `other-stores-matrix-keys`.|
|Y provider runtime / future shards — needs plugins|No bundled opener after 0.21.6 (`Z:plugin-catalog/holographic.yaml:1–6`). Bundled deterministic pre-HRR repair is §3, **not** owed vector generation. New plugin's input acceptance UNKNOWN; absent provider cannot serve memory but core conversion independent.|See `other-stores-holographic-shards`.|
|Q oldest 200 replay — in-flight delivery, needs network/plugins|`A:Q:367–393`, `v0.23.5:Q:194–205,226–233`; SELECT by id ASC LIMIT 200, json.loads, enqueue; after 0.23.5 no bundled handler (`Z:hermes_cli/memory_provider_migration.py:46–53`). Success requires provider, not a local marker. Never delete/renumber rows or loop to simulate successful delivery. No later core consumer.|See `other-stores-retaindb-replay`.|
|F Honcho setup pin alias/clone — opt-in + needs provider|Before floor through 0.21.5: interactive setup (not ordinary open) pops legacy `pinPeerName`, copies only if `pinUserPeer` absent, at root and active host; in-memory until successful wizard save; profile clone can inherit old default pin into **new** block (`A:plugins/memory/honcho/cli.py:55–57,379–391,555–557`, `v2026.9.24:plugins/memory/honcho/cli.py:280–304,819–849`). No unconditional file conversion, no creating a profile or committing a cancelled setup. From 0.21.6 bundled wizard gone, core preserves file; successor acceptance UNKNOWN (`Z:plugin-catalog/honcho.yaml:1–6`).|See `other-stores-honcho-pin`.|
|F Honcho history / memory-file transfers — needs network/owner|`A:plugins/memory/honcho/session.py:776–815,848ff`: `prior_history.txt` upload helper through 0.21.0 only (`git grep -n 'def migrate_local_history' TAG -- plugins/memory/honcho`); not a SQLite migration. Memory files uploaded for cached session at floor; **0.20.1** now requires declared owner matching peer (`v2026.8.13:plugins/memory/honcho/session.py:1124–1172`), through **0.21.5** (`v2026.9.24:plugins/memory/honcho/session_migration.py:13–75`, nonempty MEMORY.md/USER.md to user, SOUL.md to AI; upload does not delete). 0.21.6+ core ignores local inputs for that transfer, no success marker or choice of remote tenant can be inferred. No §3 dependency.|See `other-stores-honcho-history`, `other-stores-honcho-memory`.|
|J Hindsight fallback reader — needs plugins|Through 0.21.4 reads profile `hindsight/config.json` then user-global legacy config then env; floor returns first parsable JSON, by 0.21.3 requires truthy dict helper output (`A:plugins/memory/hindsight/__init__.py:361–387`, `v2026.9.7:plugins/memory/hindsight/__init__.py:236ff`, `v2026.9.21:plugins/memory/hindsight/__init__.py:258–280,694`). No implicit copy into home. From 0.21.5 bundled reader/legacy local-mode interpretation gone, not deletion; external acceptance UNKNOWN (`Z:plugin-catalog/hindsight.yaml:1–6`). No §3 dependency.|See `other-stores-hindsight-mode`.|
|G generic plugin/SDK DBs — needs plugins|`Z:plugins/plugin_storage.py:27–47` opens a path but supplies no caller DDL/version ladder. Unknown schema/oldest reader, no core step depends on it. Includes nonbundled memory providers, never manipulate their tables based on basename.|See `other-stores-plugin-version`.|
|B Chromium snapshot refresh/remove — opt-in/browser-owned|`Z:hermes_cli/browser_connect.py:413–423,460–535`, `Z:browser/session_real_profile.py:101–122`. Copies browser DB images; no Hermes schema or conversion predicated on row values. Old browser-format support belongs to installed browser; no core step requires refresh.|leave|

The only user-facing notices for this area are `other-stores-matrix-keys`, `other-stores-holographic-shards`, `other-stores-honcho-pin`, `other-stores-hindsight-mode`, `other-stores-plugin-version`, `other-stores-retaindb-replay`, `other-stores-honcho-history`, `other-stores-honcho-memory` (PASSES.md §4). Apply the listed predicates, not mere file presence.

## 7. Capabilities and engine gaps

- SQLite FTS5 for Y; ordinary transactional DDL/rename, ADD COLUMN, IF NOT EXISTS, UPSERT, composite PK, unique indexes, JSON1 `json_valid/json_extract` for R. No trigram, `writable_schema`, SDK/native crypto or network implementation for these steps. Use engine overlay for both R writer and sibling S reader, checkpoint/journal handling per `engine/api.py:66–76,107–112`.
- Configured Y paths: `Step.datum` is one static relative path, not per-home resolved external targets. Bind concrete in-home paths or owe an override which cannot be expressed; don't follow guessed absolute config or external account fallbacks. External SDK-only work uses `Notice` even on no-step migrations (`engine/api.py:195–201`). `HomeView` has no chmod or mount-capability API; engine must own owner-only files/WAL sidecars and real-filesystem WAL fallback, not derive modes from staging volume.
- Schema and rung share a SQLite transaction in Hermes; outer staged transaction must keep rename/copy/drop, ADDs and stamp atomic. `needed`/plan against a pre-step image missing tables/columns must not prepare SQL referencing them: recheck after schema creation. No reason to probe PIDs or query a live holder. Never treat a temporary memory fallback as persisted output.

## 8. Unknowns

- UNKNOWN: SDK release-specific Matrix DDL, keys/device under which each historical account is readable, installed successor behavior for Holographic, Honcho, Hindsight, RetainDB and arbitrary plugin/Chromium schema. No network or SDK execution used. Presence of a file is not proof of successful external conversion.
- UNKNOWN: absolute/host-env-only path overrides, custom shard rules or caller-supplied DB filenames outside a known home; first user/owner/session to activate a provider or finish its wizard. Preserve/report, never bind to the default profile by convenience.
- UNKNOWN: historical origin of already-compatible unversioned schemas, or safe interpretation of ambiguous partial DDL, unsupported telemetry/verification stamps, duplicate canonical run IDs, or a terminal package whose only remaining body is in DB. Flag rather than silently repairing by inference. No evidence that raw grep counts alone distinguish third-party writers, arbitrary browser snapshot contents or every externally supplied store.
