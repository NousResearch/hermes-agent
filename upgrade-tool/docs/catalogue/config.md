# Catalogue: config

## 1. Data in this area

|Home-relative path|Scope, members, lifetime|
|---|---|
|`config.yaml`|Each-home, before 0.20.0–1.0.2. Only the live root and named home documents; not copies inside archives. A sibling scan is a dispatcher, not a second schema. `v2026.8.3:hermes_cli/config.py:1813–1843`; `v1.0.2:hermes_cli/update_cmd_config.py:31–80`.|
|`.env`|Each-home, before floor–present. #13 changes assignments, #49 deletes them; #52 **reads** the file. Sanitization, credential migration and sibling seeding belong elsewhere.|
|`SOUL.md`, `logs/curator/`|Each-home; already possible at floor. #41 visits the **whole roster**, not just the home being stamped. #23 mkdir is a below-floor side effect. Other SOUL seeding/repair is not #41.|
|`config.yaml.bak.*`, `config.yaml.corrupt.*.bak`, `config.yaml.bak-pre-migrate-*`, `{config.yaml,.env}.bak-YYYYMMDDTHHMMSSZ[.n]`|Each-home. Loose backups already at floor; not one naming convention. Only three specific families relocate, from 0.21.2. UTC boot preimages are not matched by the sweep. `v2026.8.3:scripts/docker_config_migrate.py:24–54`; `v2026.9.11:hermes_cli/config_backups.py:23–80`; `v1.0.2:hermes_cli/post_update.py:28–59`.|
|`backups/config/<source-name>.<reason>.<YYYYMMDD-HHMMSS>` and relocated basenames|Each-home, 0.21.2–present. Enumerate direct regular files by basename prefix, descending lexical order per reason. Reason examples: `good`, `corrupt`, `pre-docker-migrate`, `pre-migrate-xai`, `pre-shrink`; not a global ring.|
|`cache/left-core-notices.jsonl`|Each-home, from 0.22.6. Hermes can create or append this file on a first-stamp relative profile pin, on boot maintenance forwarding migration notices (including `backend: off`) or, from 0.23.2, a failed-rung warning, and during left-core startup recovery without a terminal sink. The offline tool models the update tail, reports its results directly, and never creates, appends or consumes the file; existing bytes and metadata stay untouched. `v0.22.6:hermes_cli/config_migrations_browser.py:134–146,168–177,198`; `v0.22.6` and `v0.23.1:hermes_cli/post_update.py:109–112`; `v0.23.2` and `v1.0.0` same path `:117–130`; `v1.0.1` and `v1.0.2` same path `:118–131`; `v0.22.6:hermes_cli/left_core_migration.py:1113–1136`; `v1.0.2:hermes_cli/left_core_migration/migrate.py:620–645`.|
|`state-snapshots/<id>/config.yaml`|Each-home, before floor–present; pre-update snapshots include selected homes. Only the snapshot id of **this update in this home** is authoritative for the tagged updater (tool: same-home pair preimage). Never migrate snapshots recursively. `v2026.8.3:hermes_cli/backup.py:1006–1011`; `v1.0.2:hermes_cli/backup.py:71,1024–1026,1647–1678,1706–1786`.|

Provenance shorthand in this file: `C=hermes_cli/config.py`, `M=hermes_cli/config_migrations.py`, `B=hermes_cli/config_backups.py`, `V=hermes_cli/config_version_stamp.py`, `U=hermes_cli/update_cmd_config.py`, `Z=v1.0.2`. A release in a citation expands to its exact `git_tag` in `upgrade-tool/src/hermes_upgrade/__init__.py:8–40`. Contrary to a common description, **the floor tag already has a separate `config_migrations.py`**; `config.py` owns its caller and final stamp. All scopes below are each-home unless noted.

`gateway.json`: immutable legacy gateway fallback consulted on specific reads; see gateway §1, not a second YAML migration (`v2026.8.3:gateway/config.py:1256–1270`; `v1.0.2:gateway/config_loader.py:729`).

## 2. Floor

`v2026.8.3:hermes_cli/config_defaults.py:3125`: stamp **33**. Inspect the raw YAML, not `load_config()` (which supplies the target defaults). An explicit integer stamp below 33 is below tool floor; Hermes's own floor is **12**, not 33. Absent file is current/current to the version reader. Empty file / null document / existing mapping with no stamp may be a fresh or hand-authored floor-compatible installation: **not** affirmative evidence of pre-floor data. Explicit malformed/bool/null is different from no key: coercion rejects bool, otherwise `max(int(value),0)` with TypeError/ValueError → 0. Reject/report ambiguous explicit bad input rather than asserting it proves a historical release. Malformed YAML can return current/current on tolerant status, never use that as a release marker. `v2026.8.3:C:1780–1843; M:43–54,647–685`. No lower-bound test from names, timestamps or bytes of backups, dotenv, SOUL, or existence of a profile; 0.20.0 can leave them unsettled. Both floor specs: `0.20.0__0.20.1.files.md:L153–159`, `0.20.0__0.20.1.stores.md:L174–182`.

Stamp ladder, in data order; group by **first** release writing a number. The same number at a later tag must not produce another release marker. #35 and #36, for example, were not released as a latest stamp between 34 and 37. A partial failure stamp is not necessarily a shipped latest stamp either.

|Releases (inclusive)|Latest|
|---|---:|
|0.20.0|33|
|0.20.1|34|
|0.20.2–0.20.4|37|
|0.20.5|38|
|0.20.6–0.21.0|39|
|0.21.1|41|
|0.21.2|42|
|0.21.3|44|
|0.21.4|45|
|0.21.5|46|
|0.21.6, 0.21.7, 0.22.0, 0.22.2|50|
|0.22.1, 0.22.3–0.22.5|51|
|0.22.6–0.23.0|52|
|0.23.1–0.23.2|53|
|0.23.3–0.23.5|54|
|0.23.6|56|
|1.0.0–1.0.2|57|

Evidence: for each of the 33 tags in data order, `git grep -nE '^ +"_config_version": [0-9]+' "$tag" -- hermes_cli/config_defaults.py`. A stamp >57 is too new. Values such as `250`, `all`, a MoA advisor string, a disabled MCP server or a missing key are not release evidence.

## 3. Routines

**Shared contract for every numbered subsection.** ID `config-rung-N`. Trigger = update tail, also boot/explicit migration as described below. Last carried = 1.0.2 unless explicitly ended. `needed` = eligible original raw stamp AND the stated transformation would change the working document or its named side file. No change solely to advertise a step. `completion marker` = stated output, plus the single common final stamp, **not one stamp per step**. `order` = ascending N, reading the previous rung's resulting raw mapping; never test against a private intermediate N stamp. `fixtures`: the inputs and arrows in each entry are minimal direct input → output deltas, with starting stamp N−1 unless otherwise specified; retain unrelated explicit paths, apply sparse-save rules below. A missing section, wrong root type of a subsection, unmatched value or a later stamp is a negative case unless a rule says otherwise. Equality means Python value equality, not YAML spelling or string coercion. `stopped-means-stale`: none; do not take application locks. `never-guess`: only use the target's constants and locally determined inputs; exceptions below. `non-determinism`: none except backup names and indicated external inputs. `markers`: only §2 stamp on the **live config** gives release evidence. No side-file/global assertion from a config stamp. `verified`: per-tag `git show`, AST function-body SHA-256 comparison of M, C, V, B, config_model_section and config_migrations_browser, registry and helper diffs, and introduction history `git log --no-merges v2026.8.3..v1.0.2 -- hermes_cli/config_migrations*.py`. A moved helper is not a new rung. `absorbs`: the common per-rung crosswalk `1.0.1__1.0.2.md:L116–155` in addition to the earlier spec referenced at each change.

**Dispatch variants inherited by all entries** (factored out rather than duplicating the ladder). Snapshot the input version before any mutation. Through 0.21.4, ordinary pass on an unstamped mapping selects **every** registered rung. From 0.21.5 select only the intersection of TO's registry with `{12,14,16,17,29,33,38,39,42,43,46,50,51,52,56}`; ordinary stamped input selects N>start. Starting at 0.22.1 (NOT 0.22.2) also select 46 and 50 once the pass is entered; current-stamp entry gates change at 1.0.1. Never assign a guessed 33 to a never-stamped file. Older numbered data is refused per DESIGN; historical entries here describe what Hermes carries, not permission to traverse a forced subfloor stamp. Number gaps 18–20,22,24,26–28,30 are not missing conversion implementations. 4,5,9 already removed before floor. `v2026.8.3:M:43–54,647–685`; `v2026.9.24:M:759–793`; `v0.22.1:M:856–898`; `Z:M:1093–1188`.

### config-first-stamp

Residual (C55): Evaluate use before stamp or external effects. Carry proved use only. Where stamping destroys the only evidence, withhold that stamp and dependent scope/receipt writes; if inseparable stop the pair. Never mark Labs by absence. See `config-split-use` in PASSES.md §4.

Damaged input (C01): the release handles “Unreadable, malformed or wrong root” as follows: Floor read_raw_config returns {} on parse failure while read_user_config_raw raises (`v2026.8.3:hermes_cli/config.py:2933-3017`). Final load can serve memory/newest good; migration rejects FailedConfigRead, not a missing file. See `v1.0.2:hermes_cli/config.py:1186–1205`; the tool applies the target rule: Hold the home byte-identical and name the affected file: no corruption copy, dotenv sanitising, default-based replacement, stamp or other dependent write, even where an early release would leave a side effect. Successful repair leaves no hold; held back: home only on unresolved input (Home config and consumers).

**Inputs (C01).** Installation data: YAML and newest good copy. Release constants: read guard. Machine facts: none beyond the shared writer. `v1.0.2:hermes_cli/config.py:1912` · `v1.0.2:hermes_cli/config_backups.py:130` · `v1.0.2:hermes_cli/config.py:1160`. `v1.0.2:hermes_cli/config.py:1186-1205` · `v1.0.2:hermes_cli/config_backups.py:130-153`. If the target cannot resolve the affected input, preserve it and report the scoped C01 error, not a §4 notice.

Left for Hermes (C53): Keep unmanaged missing config absent and retain original dotenv until actual browser moves justify creation. The next eligible bootstrap or real first stamped save can still adopt them.

Left for Hermes (C05): Keep missing YAML absent unless a real first writer creates it. Merge explicit changes rather than dumping a template, since setup seeds only an absent file and defaults work without it.

Fresh branch (FRESH.md §3, Files and directories): An absent read never dumps defaults. On actual first save use the target YAML writer and re-evaluate later writers against the staged mapping. From 0.22.6 require real browser moves for unmanaged missing-file adoption; do not infer Labs use from 0.23.6. Coordinate real onboarding and plugin publication from 1.0.1. Require actual topology for multiplex saves.

- Datum: missing or never-stamped `config.yaml`; startup/migration entry or save about to write first explicit stamp. Introduced 0.22.6; through 1.0.2. Not a reason to create a YAML for every home.

|First|Last|Behaviour and source|
|---|---|---|
|0.22.6|0.23.5|If outgoing map has stamp but disk lacked the key, unless frozen worker, record pre-split use of eligible left-core rows, adopt the home's browser env as #52. Missing-file helper on unmanaged home starts from `{_config_version:latest}` and **writes only when browser moves list nonempty**, even if recording core use alone changed the candidate. `v0.22.6:V:78–113`.|
|0.23.6|1.0.0|Pass `first_stamp=True`: do NOT infer Labs #55 use from absent/unstamped config. Camofox still eligible. `v0.23.6:V:86–121`.|
|1.0.1|1.0.2|`stamp_new_config` also used by PM plugin publication, onboarding, left-core first creation. Pin notices scoped to target home, or queued until exclusive creation succeeded. Existing files are not newly created just because unstamped. `v1.0.1:V:86–129`; `Z:pm/client.py:343–373; hermes_cli/onboarding_run.py:83–121; hermes_cli/left_core_migration/migrate.py:268`.|

Fixture: no config, home `.env` contains only `AGENT_BROWSER_HEADED=1` → stamp latest and `browser: {headed: true}`; no moves → no config; ordinary first-stamping save may still record `_left_core_used`. `needed` on existing file is conditional on a real save furnishing its first stamp, never every load. Order before missing-file current shortcut and before ordinary first write. Compare #52 for unresolved inputs. Absorbs `0.22.5__0.22.6.files.md:L38–49`, `0.23.5__0.23.6.files.md:L57`, `1.0.0__1.0.1.files.md:L42`.

Use the tagged `record_core_use` on the same candidate, before stamp. No second save or installation; first stamp is not evidence for the 55 rows.

- Sources and absorbed entries: `v0.22.6:hermes_cli/left_core_migration.py:792–856`; `0.22.5__0.22.6.files.md:L26`; `v0.23.6:hermes_cli/config_migrations.py:816–829,1044–1060`; `hermes_cli/left_core_migration/{homes.py:48–136,platform_use.py:44–79,152–182}`; `1.0.0__1.0.1.files.md:L35`; `hermes_cli/left_core_migration/migrate.py:127–143`; `0.23.5__0.23.6.files.md:L32`.

### config-backups-relocate

**Good-load backup (class (c), whole unit).** From 0.21.3 an effective config load that reaches successful user-file parsing and merge (and target post-merge processing before the hook) calls `backup_config(config_path, "good")`. Reproduce the hook at each reached load in the modeled update, on the bytes visible at that point, with the migration clock. A cache hit, absent source, parse/merge failure, ignored user source, or last-known-good fallback does not reach that call. A zero-byte or nonregular source is skipped by the helper. Final file-tooling gate applies. See `v2026.9.14:hermes_cli/config.py:2198–2221`, `v1.0.2` same path `:2016–2044`. Exact call placement/count around the ladder is the config author's separate call-graph derivation; do not infer a load from the existence of a rung or replay startup just to write a copy.

At each reached hook: gate, ensure `backups/config`, move recognized loose siblings, run the target's carried mode sanitation, list newest same-reason copy, skip equal or occupied/link destination, copy source bytes via the tagged `copy2` semantics to `config.yaml.good.<local YYYYMMDD-HHMMSS>`, secure the new copy where carried, then prune the reason ring. Keep five; from 1.0.1 spare the largest stale `good` at least `max(1024, 2 × largest recent size)` (ties by name). Earlier comparison is `filecmp.cmp(..., shallow=False)`; direct bytes from 0.22.3; world-bit sanitation from 0.23.2. No prune on a skip, but sweep/sanitation precede dedup. Each tagged load point consults its clock literally: two reached loads in the same local filename second can leave only one copy (existing destination is skipped); one good copy per pair is not by itself a deviation. Do not force a new filename or delay the next load. Mode work here is the actual tagged operation of the effective update load, not a side effect of some other eager conversion. Respect tagged failure boundaries. `v2026.9.14:hermes_cli/config_backups.py:22–28,45–69,92–100`; `v0.22.3` same path `:55–64`; `v0.23.2` `:53–84`; `v1.0.2` `:46–86,96–110`.

**Outside this rule:** 0.21.2 has the backup helper but no successful-load hook (explicit invocation, not an automatic `good` copy); do not synthesize diagnostic corruption copies, last-known-good fallback/restore, explicit backup requests or boot-wrapper rollback copies. The tool neither creates nor prunes the updater’s quick/full snapshots. Save-triggered `pre-shrink` remains separately inventoried, not assigned here (`v2026.9.11:hermes_cli/config_backups.py:45–80`; `v1.0.2:hermes_cli/config.py:2041–2048,2171–2176`; `v1.0.2:hermes_cli/post_update.py:28–151`).

Fresh branch (FRESH.md §3, Files and directories): On a qualifying nonempty source, ensure the parent before sweeping, apply the carried permission and deduplication rules, then create the actual reason copy once, including good loads from 0.21.3. Recheck permissions before publication (`v2026.9.11:hermes_cli/config_backups.py:45–63`, `v1.0.2:hermes_cli/config_backups.py:46–86`).

- Each-home; first backup of nonempty file including a successful effective load from 0.21.3. Introduced 0.21.2; through 1.0.2. A missing parent or an eligible new reason copy qualifies even without loose siblings. Relocation requires an eligible triggering source plus a regular non-symlink loose sibling matching exactly `config.yaml.bak.[0-9]*`, `config.yaml.corrupt.*.bak`, `config.yaml.bak-pre-migrate-*`. Move via **replace** under `backups/config/`, unchanged basename/content, before deduplication of the new backup; skip OSError per file. No global migration of backups of backups. A collision replaces, not suffixes; do not follow a planted source link. Fixture: `config.yaml.bak.123` moves, `config.yaml.bak-my-note` and Docker `config.yaml.bak-20260803T120000Z` stay. No stamp/date inference.

|First|Last|Delta/source|
|---|---|---|
|0.21.2|0.21.2|On backup invocation; `v2026.9.11:B:45–80`.|
|0.21.3|0.23.1|Successful config load requests `good`, hence also gathers loose files. `v2026.9.14:B:45–100`; `0.21.2__0.21.3.md:L64,90`.|
|0.23.2|1.0.2|Secure moved files plus new copies, revisit existing backups' world bits (next routine). `v0.23.2:B:44–85,111–121`.|

Absorbs `0.21.1__0.21.2.md:L37,87,100`; `0.22.0__0.22.2.md:L40`; `0.22.2__0.22.1.files.md:L51`; `0.22.3__0.22.4.md:L63`; `0.22.4__0.22.5.md:L64`.

### config-backups-permissions

Fresh branch (FRESH.md §3, Files and directories): On a qualifying nonempty source, ensure the parent before sweeping, apply the carried permission and deduplication rules, then create the actual reason copy once, including good loads from 0.21.3. Recheck permissions before publication (`v2026.9.11:hermes_cli/config_backups.py:45–63`, `v1.0.2:hermes_cli/config_backups.py:46–86`).

0.23.2–1.0.2, each-home, same backup trigger. After relocation and **before** equal-bytes shortcut, enumerate `list_config_backups(config_path)` and drop only other/world bits on every non-symlink (preserve shared-group access on existing copies); secure new copy and newly relocated legacy files via target secure-file policy. `v0.23.2:B:44–85,111–121`; `Z:B:46–86`. Fixture existing `0644` → `0640` on world-bit sweep, unaffected link; secure-new policy may differ from existing-file sweep. Needed: eligible old mode or a qualifying copy requiring secure publication. Completion = actual mode, not release evidence. Platform/mode support §7.

Left for Hermes (C58): On a forced run, an explicitly present, valid raw `_config_version` N below 33 withholds the whole ladder and stamp advance, including stamp-independent steps. Report `config-below-supported-floor` (fixed text; the stamp value is not printed, and the text does not promise that Hermes migrates it: below 12 Hermes refuses too), once per home per invocation; do not infer N from defaults, missing or malformed input, or report a plan-only refusal as a committed forced run. Hermes 1.0.2 admits explicit stamps at least 12 (not all below 33): `v1.0.2:hermes_cli/config_migrations.py:27,933–935,1103–1113,1145–1158`, `hermes_cli/config.py:1168–1170,1179–1207`.

### config-rung-12

**Inputs (C12).** Installation data: raw stamp, provider list and existing provider map. Release constants: normalizer. Machine facts: none beyond the shared writer. `v1.0.2:hermes_cli/config_migrations.py:192` · `v1.0.2:hermes_cli/config_providers.py:290` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v2026.8.3:hermes_cli/config_migrations.py:76-143` · `v2026.8.16:hermes_cli/config.py:1286-1321` · `v2026.8.19:hermes_cli/config.py:1348-1597` · `v2026.9.11:hermes_cli/config_providers.py:184-295` · `v2026.9.21:hermes_cli/config_providers.py:186-300` · `v1.0.2:hermes_cli/config_providers.py:130-157`.

1. On due raw config.yaml with list candidates use TO field forwarding, not effective credentials. Translate literal unresolved URL expressions when the normalizer accepts them; do not evaluate key_cmd. Separate output from authentication: defer binding and pruning for a managed endpoint with no proven effective owner. Test duplicate names and an invalid first URL with valid second alias; retain first provider, use fallback only where supported.

No notice applies. If nothing translates retain the original list; after a translation follow the tagged whole-list removal even for mixed input. Preserve undecidable pool ownership separately.

Ownership (C12): Raw list conversion does not require a live credential. Preserve unresolved pool bindings, suppressions and candidates; do not prune without proof. No provider-list notice applies.

Before 0.20.0–1.0.2; below floor for stamped input, **still relevant to unstamped**. Nonempty `custom_providers` list → `providers` map. Iterate dictionaries with URL, slugify string name (lower, spaces to hyphens, remove parentheses, collapse repeats, trim hyphens), else hostname dots→hyphens or `endpoint`; on collisions suffix starting at migrated count, never overwrite. Target converter determines copied fields, transport aliases, placeholder API key removal; drop entire old list only if ≥1 translated; mixed invalid entries then disappear. `v2026.8.3:M:76–143`; `Z:M:192–246`. Variants include transport canonicalization at 0.20.2 (`0.20.1__0.20.2.files.md:L50`); retained fields at 0.20.5, 0.21.2, 0.21.4 (non-string name fallback; `catalog_provider`, `session_affinity_header`), use TO's `_custom_provider_entry_to_provider_config` not an allowlist from the last release. `0.20.4__0.20.5.md:L59`; `0.21.1__0.21.2.md:L114`; `0.21.3__0.21.4.files.md:L41`. Not a sweep of already-modern providers.

|First|Last|Persisted provider-entry variant (in addition to common writer)|
|---|---|---|
|0.20.0|0.20.1|After normalization emit `api` from first usable base_url/url/api. Forward present normalized `name,api_key,key_env,models,context_length,rate_limit_delay,discover_models,extra_body,extra_headers,ssl_ca_cert,ssl_verify`; `model`→`default_model`, `api_mode`→`transport`. List model ids → map of trimmed ids to `{}`; dict list members use id then name and preserve other members as metadata. Do not copy unknown raw fields. `v2026.8.3:C:1284–1513`.|
|0.20.2|0.20.4|Canonicalize known aliases in transport case-insensitively, trim unknown without changing case. Exact map `v2026.8.16:C:1286–1321`: OpenAI/chat aliases → `chat_completions`, responses → `codex_responses`, messages → `anthropic_messages`, Bedrock → `bedrock_converse`. Reading `key_cmd` in the normalizer is not yet forwarding it in the emitter.|
|0.20.5|0.21.1|Remove internal `__explicit_model_allowlist__` and `__discovered_model_catalog__` from models map; literal true discovery marker or explicit `models_discovered:true` → top-level `models_discovered:true`. Runtime `capabilities` at 0.21.0 not in writer's forwarding tuple. `v2026.8.19:C:1348–1597`; `v2026.9.7:hermes_cli/config_providers.py:150–181,276–296`.|
|0.21.2|0.21.3|Persist normalized `key_cmd` and string as well as boolean `discover_models`. `v2026.9.11:hermes_cli/config_providers.py:184–295`; `git show 520e63661c8`.|
|0.21.4|0.21.5|Also `catalog_provider`/`session_affinity_header`; malformed name falls back to URL slug. `v2026.9.21:hermes_cli/config_providers.py:186–300; M:113–168`.|
|0.21.6|1.0.2|Invalid candidate URL raising `ValueError` in `urlparse` skipped; still scan later URL aliases. Placeholder-braced URL may be accepted unvalidated. `git show fb5cbcb25ae`; `Z:hermes_cli/config_providers.py:129–157,293–312`. Fixture `base_url:'http://[',url:'https://ok.example'` with name `Test` now yields `providers.test.api:'https://ok.example'`, absent a conflicting key.|

### config-rung-13

Before 0.20.0–1.0.2, **below floor**; also unstamped through 0.21.4 only. Nonempty `LLM_MODEL`, `OPENAI_MODEL` → empty assignment using `save_env_value`, not deletion; per-variable failure best effort. `v2026.8.3:M:146–163`; `Z:M:249–265`. No environment injection.

### config-rung-14

Before 0.20.0–1.0.2, below floor but selected for unstamped. Remove `stt.model`, move value to missing `stt.<provider>.model`; `local`/`local_command` place only exact `_LOCAL_WHISPER_MODELS` member in `stt.local`, else discard. 0.21.4 treats non-string provider as local, replaces malformed target scalar only on placement. `v2026.8.3:M:166–218`; `v2026.9.21:M:193–224`; `0.21.3__0.21.4.files.md:L42`.

### config-rung-15

Before 0.20.0–0.20.5, **below floor** or early unstamped; seed missing `display.interim_assistant_messages:true`, subject to default stripping. Dropped 0.20.6, runtime default instead; do not persist or overwrite an explicit false. `v2026.8.3:M:221–237`; `git show 3963fc6f219`; `0.20.5__0.20.6.files.md:L58`.

### config-rung-16

Before 0.20.0–1.0.2, below floor but selected for unstamped. Copy nonempty `display.tool_progress_overrides` members to missing `display.platforms.<p>.tool_progress` (do **not** pop old map in rung); 0.21.4 replaces malformed platform destination. `v2026.8.3:M:240–266`; `v2026.9.21:M:227–247`; `Z:M:308–326`.

### config-rung-17

Before 0.20.0–1.0.2, below floor but selected for unstamped. Pop `compression.summary_{model,provider,base_url}`; stripped nonempty values, excluding `provider:auto`, fill missing/falsy `auxiliary.compression` slots or `provider:auto`; only commit when value moved or any popped value non-null. From 0.21.4 replace malformed destination only if needed. `v2026.8.3:M:269–308`; `v2026.9.21:M:250–279`; `Z:M:329–357`.

### config-rung-21

**Inputs (C21).** Installation data: raw config, plugin directories, manifests and exclusions. Release constants: name rules. Machine facts: platform path ordering. `v2026.8.3:hermes_cli/config_migrations.py:311` · `v2026.9.24:hermes_cli/config_migrations.py:759` · `v1.0.2:hermes_cli/config_migrations.py:388` · `v1.0.2:hermes_cli/config_migrations.py:1103` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v2026.8.3:hermes_cli/config_migrations.py:340-366` · `v1.0.2:hermes_cli/config_migrations.py:360-397`.

1. Need due home config without enabled key. Read sorted direct user plugin directories only; prefer plugin.yaml else plugin.yml, skip missing, parse with target YAML reader, parse failure gives empty map; name or directory basename. Omit disabled names, retain order and duplicates. An outer enumeration exception at the floor resets result to []; write even empty list. No bundled discovery or activation. Test disabled name and malformed manifest: only fallback basename survives. Already enabled, even empty, vetoes; no blanket adoption from 0.21.5.

No separate notice applies. Preserve unresolved inputs and report any unsatisfied prerequisite as a scoped error, not a successful write.

Before 0.20.0–1.0.2, **below floor**, unstamped only through 0.21.4; grandfather discovered installed non-bundled non-disabled user plugins into `plugins.enabled`, do not download or execute them. `v2026.8.3:M:311–380`; `Z:M:360–405`.

### config-rung-23

Before 0.20.0–1.0.2, **below floor**, unstamped only through 0.21.4; seed missing curator / auxiliary.curator defaults subject to save filter; best-effort `mkdir logs/curator/`, even if no YAML work. `v2026.8.3:M:383–471`; `Z:M:408–452`.

### config-rung-25

Before 0.20.0–1.0.2, **below floor**, unstamped only through 0.21.4; `model_catalog.ttl_hours == 24` → 1. `v2026.8.3:M:474–492`; `Z:M:941–945`.

### config-rung-29

Before 0.20.0–1.0.2, below floor but selected for unstamped. Pop `write_mode` by membership from mapping `memory`, `skills`; overwrite `write_approval` with true iff trimmed lowercase old string is `approve`, false otherwise. `v2026.8.3:M:495–525`; `Z:M:455–473`.

### config-rung-31

Before 0.20.0–1.0.2, **below floor**, unstamped only through 0.21.4; `agent.verify_on_stop` absent/null/case-trimmed `auto` → false; create section if necessary, save filter applies. `v2026.8.3:M:539–571`; `Z:M:947–958`.

### config-rung-32

Before 0.20.0–1.0.2, **below floor**, unstamped only through 0.21.4; `agent.verify_on_stop is True` → false, NOT integer 1. `v2026.8.3:M:574–604`; `Z:M:959–970`.

### config-rung-33

Before 0.20.0–1.0.2 (`git tag --contains 6e369a37622`, including `v2026.7.7`); below floor for stamped input; selected for unstamped. Pop `delegation.max_async_children` even if malformed. If int-convertible >3 and greater than int(current cap, default/fallback 3), write that integer to `max_concurrent_children`. `v2026.8.3:M:607–644`; `Z:M:480–505`. No re-run on ordinary stamp 33.

### config-rung-34

**Inputs (C34).** Installation data: raw stamp, YAML definitions, display name and agent prompt. Release constants: presets and renderer. Machine facts: none beyond the shared writer. `v2026.8.13:hermes_cli/config_migrations.py:647` · `v1.0.2:hermes_cli/config_migrations.py:508` · `v1.0.2:hermes_cli/personality.py:47` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v2026.9.14:hermes_cli/personality.py:15-99` · `v1.0.2:hermes_cli/personality.py:15-99`.

1. Copy the exact builtin definitions, neutral names, precedence and prompt renderer per target; use raw config only. Test a builtin rendered prompt and a one-character edit: clear only the former; a nonneutral display name clears independently. Never infer old prompt identity by semantic similarity.

No separate notice applies. Preserve unresolved inputs and report any unsatisfied prerequisite as a scoped error, not a successful write.

0.20.1–1.0.2. (1) For mapping display, normalize `str(personality or '').strip().lower()` using TO's neutral-name set; only nonneutral names → `''`, including unknown names. (2) Independently, for mapping agent, `prompt_text` normalizes str/list/nonstring; only nonempty exact member of rendered personality text set → `agent.system_prompt:''`. Keep unmatched manual text **including its original type/whitespace**. Fixture: `agent.personalities:{mine:{system_prompt:p,tone:t}}`, matching `['p','Tone: t']` → `''`; `'my own'` stays. 0.20.1–0.21.2 uses builtins + agent personalities; 0.21.3 adds root definitions, lower precedence than agent. `v2026.8.13:M:647–718`; `git show 44ce128a271`; `Z:hermes_cli/personality.py:47–100`. Value-sensitive so not for unstamped from 0.21.5. Absorbs `0.20.0__0.20.1.files.md:L22`.

### config-rung-35

0.20.2–1.0.2. Only `display.background_process_notifications` string with `strip().lower()=='all'` → `'concise'`; `off` unchanged. `v2026.8.16:M:721–754`; `0.20.1__0.20.2.files.md:L24`.

### config-rung-36

0.20.2–1.0.2. `delegation.max_iterations == 50` → 250; `'50'` unchanged. Later #57 can remove this same 250. `v2026.8.16:M:757–784`; `0.20.1__0.20.2.files.md:L28`.

### config-rung-37

0.20.2–1.0.2. `delegation.max_concurrent_children == 3` → 10; 4 unchanged. Follows #33 and does not undo a raised limit. `v2026.8.16:M:787–815`; `0.20.1__0.20.2.files.md:L32`.

### config-rung-38

0.20.5–1.0.2. In list `plugins.enabled`, remove **every** exact string `nemo_relay` or `observability/nemo_relay`; retain order, duplicates of other values, disabled list; no replacement plugin. Unstamped eligible. `v2026.8.19:M:818–846`; `Z:hermes_cli/relay_plugin_cutover.py:10–33`; `0.20.4__0.20.5.md:L31`.

|First|Last|Behaviour and source|
|---|---|---|
|0.20.5|1.0.2|Remove both exact aliases from enabled list only. `v2026.8.19:hermes_cli/config_migrations.py:818–846`.|

- Fixture `[null,nemo_relay,x,x,observability/nemo_relay]` → `[null,x,x]`; stamped 38+ → unchanged.

- Final writer: `v1.0.1:hermes_cli/config_migrations.py:560`.

### config-rung-39

0.20.6–1.0.2. In each mapping `platform_toolsets`, `known_builtin_toolsets`, each list value `[x,bfl,bfl]` → `[x]`; exact case-sensitive `bfl`, not aliases or scalar strings. Empty result is a list subject to common writer. Unstamped eligible. `v2026.8.27:M:830–863`; `0.20.5__0.20.6.files.md:L32`.

### config-rung-40

0.21.1–1.0.2. `model_catalog.ttl_hours == 1` AND **no** `ttl_minutes` key → remove hours; do not insert 20 minutes. `ttl_minutes:null` prevents removal. `v2026.9.7:M:621–629`; `0.21.0__0.21.1.files.md:L31`.

### config-rung-41

0.21.1–1.0.2. One eligible starting config triggers default + named roster, even if a sibling's own stamp is current. For each regular readable SOUL with literal `## Messaging other agents`, replace regex `\n*## Messaging other agents[ \t]*\n.*?(?=\n## |\Z)` (DOTALL) with newline, `.strip()+'\n'`; skips missing/OSError. E.g. `A\n\n## Messaging other agents\nold\n### sub\nx\n## Keep\ny\n` → `A\n\n## Keep\ny\n`. Not an unconditional global SOUL cleanup. At 0.21.1–0.21.3 the roster is root plus **all directories** directly under profiles, sorted; 0.21.4 narrows to non-`default` legal IDs satisfying `named_profile_is_live` (`v2026.9.21:tools/bot_mode_probe.py:72ff`). Original UTF-8 read; 0.21.6 UTF-8-sig read, UTF-8 output on rewrite; 1.0.1 effect deferred and profile layout root resolution includes resolved aliases. `v2026.9.7:M:521–542; tools/bot_mode_probe.py:21–30,71ff`; `v0.21.6:M:537–558`; `Z:M:607–634; bots/roster_probe.py:23–35,66–68,88ff`. Not eligible for unstamped since 0.21.5. Absorbs `0.21.0__0.21.1.files.md:L39`, `1.0.0__1.0.1.files.md:L35`.

|First|Last|Behaviour and source|
|---|---|---|
|0.21.1|0.21.3|Root and direct profile directories; remove matching heading through next level-two heading or EOF. `v2026.9.7:hermes_cli/config_migrations.py:521–542`.|
|0.21.4|0.21.4|Only live valid roster entries. `v2026.9.21:tools/bot_mode_probe.py:72–94`.|
|0.21.5|0.21.5|Not on unstamped pass. `v2026.9.24:hermes_cli/config_migrations.py:759–793`.|
|0.21.6|1.0.0|BOM-aware read, plain UTF-8 write on change. `v0.21.6:hermes_cli/config_migrations.py:537–558`.|
|1.0.1|1.0.2|Local-files guard; effect after successful rung, before single YAML commit. `v1.0.1:hermes_cli/config_migrations.py:607–634`; `v1.0.1:hermes_cli/config.py:1220–1226`.|

Completion is transformed content; an unterminated heading at EOF can survive the regex.

- Sources and absorbed entries: `v2026.9.7:tools/bot_mode_probe.py:20–27,57–75`; `v0.21.6:hermes_cli/config_migrations.py:537–553`; `git grep -n '_clean_legacy_souls\|_migrate_to_41' v1.0.1`; `v1.0.2:hermes_cli/config_migrations.py:607–635`; `0.21.0__0.21.1.files.md:L37`; `0.21.3__0.21.4.files.md:L43`; `0.21.5__0.21.6.files.md:L68`.

### config-rung-42

0.21.2–1.0.2. `cron.model_drift_guard` **non-null** → remove. False qualifies; null does not. No job rewrite by this rung. `v2026.9.11:M:632–639`; `0.21.1__0.21.2.md:L29`.

### config-rung-43

0.21.3–1.0.2. `gateway.multiplex_profile_allowlist` present → remove, including `[]` and null; do not distribute its members elsewhere. `v2026.9.14:M:642–649`; `0.21.2__0.21.3.md:L28`.

### config-rung-44

0.21.3–1.0.2. Independently `curator.stale_after_days ==30` → 14; `archive_after_days ==90` → 30. Distinct from introducing defaults into missing fields. Two registered operations at same number through 0.23.1; from 0.23.2 one mutation/write, no half-rung retry. `{stale_after_days:30,archive_after_days:80}` → `{stale_after_days:14,archive_after_days:80}`. `v2026.9.14:M:653–662`; `git show 0ccc190805f`; `Z:M:755–765`; `0.21.2__0.21.3.md:L36`.

### config-rung-45

**Inputs (C45).** Installation data: explicit and known lists, disabled toolsets, platform keys, projected registrations and eligible `cache/plugin_toolset_keys.json`. Release constants: configurable keys. Unavailable: registry. Machine facts: none beyond the shared writer. `v1.0.2:hermes_cli/config_migrations.py:637` · `v1.0.2:hermes_cli/config_migrations.py:1113` · `v1.0.2:hermes_cli/config_migrations.py:1146`. `v2026.9.21:hermes_cli/config_migrations.py:561-600` · `v2026.9.21:hermes_cli/tools_config.py:154` · `v2026.9.21:hermes_cli/tools_config.py:496` · `v1.0.2:tools/toolsets.py:766-776` · `v1.0.2:tools/toolsets.py:882` · `v1.0.2:hermes_cli/toolset_scope.py:10` · `v1.0.2:hermes_cli/config_migrations.py:637-673` · `v2026.9.21:hermes_cli/plugins.py:1671-1675` · `v1.0.2:hermes_cli/plugins.py:1046-1104`. See the [target Machine facts and stock defaults](MACHINE-FACTS.md).

1. Copy CONFIGURABLE_TOOLSETS and platform scope at TO, earlier tools_config then tools/toolsets; include only statically proved projected plugin keys. Do not execute registry callbacks. Explicit builtin plus unknown is enough; unknown alone preserves the list with PASSES.md §4 notice. Test prior decline unchanged versus proven explicit tool gaining connections exactly once. Re-evaluate the known list only with the corresponding saved list.
2. Read `cache/plugin_toolset_keys.json` using the tagged reader when its discovery-in-progress branch is established. A cold projected view takes precedence where supplied. Cached membership is not unconditional live membership; if the only decisive key could differ, keep the residual. `v2026.9.21:hermes_cli/plugins.py:1671-1675`, `v1.0.2:hermes_cli/plugins.py:1046-1104`.

Preserve undecidable rows and their dependent proof. Report `config-connections` only under PASSES.md §4.

0.21.4–1.0.2. (1) Require mapping `platform_toolsets`, `connections` not among parsed agent.disabled_toolsets. (2) For each list missing connections, require platform allowed and some member's string in TO's configurable or plugin key set (composite alone does not count). If known_builtin_toolsets[platform] list includes connections user declined: skip. (3) Replace list with sorted unique stringified members + `connections`; do likewise for **existing list** of known entries only. CLI explicit `[web]` with no known list → sorted `[connections, web]` when `web` in configurable set; no known list invented. Platform/plugin lookup cannot be guessed: copy target's static keys/allowed platforms; owe indeterminate plugin-only case, never import plugin. `v2026.9.21:M:561–605`; `Z:M:637–679`; `0.21.3__0.21.4.files.md:L25`.

### config-rung-46

0.21.5–1.0.2. In `mcp_servers` dict select dict entries with present `disabled`, where target bool parser with default false returns true. Delete only that member and force `enabled:false`, even over `true`; inert `disabled:false/null/'unknown'` retained. 0.21.5 uses bool/int nonzero and trimmed case-insensitive strings `true,1,yes,on`; 0.23.2 also accepts nonzero floats. 0.22.1 begins independent scheduling inside the pass; 1.0.1 probes at entry on equality including siblings. Fixture current 57 with `{disabled:' YES ',enabled:true}` → `{enabled:false}` at 1.0.1 without stamp change. Not the suspicious-command validator. `v2026.9.24:M:608–631`; `v0.22.1:M:874–898`; `v0.23.2:M:651–674`; `Z:tools/mcp/models.py:230–242; M:1116–1129`. Absorbs `0.21.4__0.21.5.md:L114`, `0.22.2__0.22.1.files.md:L33`, `1.0.0__1.0.1.files.md:L30,36`.

- Absorbs: `0.21.4__0.21.5.md:L26`.

### config-rung-47

0.21.6–1.0.2. `compression.threshold_tokens == 256000` → remove (no replacement null); null and explicit other numeric stay. `v0.21.6:M:821–831` (registry; locate by `git grep -n 'old=256000'`); `0.21.5__0.21.6.files.md:L35`.

### config-rung-48

0.21.6–1.0.2. In `terminal`, drop exact seeded `docker_image`, `modal_image`, `daytona_image` matching either `nikolaik/python-nodejs:python3.11-nodejs20` or `nikolaik/python-nodejs:python3.14-nodejs22`; `singularity_image` requires `docker://` prefix on same source. Do not write `nousresearch/hermes-sandbox:desktop`; absent means unpinned. Custom/prefixed-on-wrong-key value stays. Per matching leaf saves through 0.23.1, one operation from 0.23.2. `v0.21.6:M:634–654`; `git show e6d9e144e8d`; `Z:hermes_cli/config_defaults.py:14–16`; `0.21.5__0.21.6.files.md:L40`.

### config-rung-49

**Inputs (C49).** Installation data: YAML and home dotenv. Release constants: retired runtime. Machine facts: none beyond the shared writer. `v1.0.2:hermes_cli/config_migrations.py:731` · `v1.0.2:hermes_cli/config.py:1186` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v0.21.6:hermes_cli/config_migrations.py:665-683` · `v1.0.2:hermes_cli/config_migrations.py:731-750`.

1. Evaluate the home file before shell fallback; no shell-only value can create a removal target. Compare YAML and dotenv independently. Test node24 in both and unrelated node22: remove the former only. Preserve failed-effect behavior, and handle unreadable inputs by A02, not a fictional successful removal.

No notice applies. Preserve inaccessible settings under A02.

0.21.6–1.0.2. (1) `terminal.vercel_runtime == 'node24'` → delete; do not insert vercel_image. (2) Independently when stripped `get_env_value_prefer_dotenv('TERMINAL_VERCEL_RUNTIME') == 'node24'`, remove assignments to that key in this home's `.env`, not blanking, not just first occurrence. `node22` stays. No environment publishing; absent key is not a reason to create `.env`. Early writer filters defining physical lines under env lock; from **0.23.5** (`git show e49fff4540f; git show f44f7bf41b3`) the special binding editor removes entire recognized quoted-name/multiline binding or refuses lossy decode. From 1.0.1 queue effect after successful rung, before single YAML commit; effect failure warns, does not rewind stamp. `v0.21.6:M:665–683; C:2800–2819`; `Z:M:731–752; C:2466ff`; `0.21.5__0.21.6.files.md:L45`; `1.0.0__1.0.1.files.md:L37`.

### config-rung-50

0.21.6–1.0.2. Remove from mapping `security` by membership exactly `tirith_enabled`, `tirith_path`, `tirith_timeout`, `tirith_fail_open`, including null; `tirith_custom` stays. In unstamped whitelist; independent once pass entered at 0.22.1, equal-stamp entry probe from 1.0.1 as #46. `v0.21.6:M:689–702`; `Z:M:767–782`; `0.21.5__0.21.6.files.md:L50`.

### config-rung-51

0.22.1–1.0.2, **absent** 0.22.2. `cron.bot_chat_delivery_timeout_seconds` present (including null) → delete; other cron keys preserved. No effect on jobs. `v0.22.1:M:831–850` (registry); `Z:M:1052–1068`; `0.22.2__0.22.1.files.md:L33`.

### config-rung-52

**Inputs (C55).** Installation data: pre-stamp YAML, legacy gateway JSON, scoped dotenv and local plugin vetoes. Release constants: platform rows. Unavailable: managed or launch-only settings. Machine facts: none beyond the shared writer. `v1.0.2:hermes_cli/left_core_migration/migrate.py:130` · `v1.0.2:hermes_cli/left_core_migration/migrate.py:142` · `v1.0.2:hermes_cli/left_core_migration/migrate.py:294` · `v1.0.2:hermes_cli/config_migrations.py:844` · `v1.0.2:hermes_cli/config_version_stamp.py:92` · `v1.0.2:hermes_cli/config_migrations_browser.py:167` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v0.22.6:hermes_cli/left_core_migration.py:219-238` · `v0.23.6:hermes_cli/config_migrations.py:816` · `v1.0.2:hermes_cli/left_core_migration/feature_use.py:99-118` · `v1.0.2:hermes_cli/left_core_migration/platform_use.py:62-79` · `v1.0.2:hermes_cli/left_core_migration/platform_use.py:152-182` · `v1.0.2:hermes_cli/config_migrations_browser.py:83-89`.

1. One pre-stamp snapshot per home. Copy each target’s feature/platform keys, toolsets, disabled aliases and truth parser. Explicit plugin disable vetoes; disabled platform can still qualify via its tools. For DingTalk check credential pair, tools and webhook; for WeCom check bot_id and callback corp_id or apps per tagged rows. Record each proved plugin once. Do not stamp away the only proof while a referenced value can still change membership: hold the indivisible stamp and downstream receipts. Test CDP versus Camofox, and both WeCom rows yielding one mark. First stamp must not newly opt into Labs.

Preserve undecidable rows and their dependent proof. Report `config-split-use` only under PASSES.md §4.

**Inputs (C52).** Installation data: scoped dotenv, YAML, recorded references, PM store roots and writable layout. Release constants: conversion keys. Machine facts: home and platform. Unavailable: old cwd or launch-only values. `v1.0.2:hermes_cli/config_migrations_browser.py:22` · `v1.0.2:hermes_cli/config_migrations_browser.py:155` · `v1.0.2:hermes_cli/config_version_stamp.py:90` · `v1.0.2:hermes_cli/post_update.py:89` · `v1.0.2:hermes_cli/config_migrations.py:1146` · `v1.0.2:hermes_cli/config_migrations.py:1113`. `v0.22.6:hermes_cli/config_migrations_browser.py:12-201` · `v1.0.2:hermes_cli/config_migrations_browser.py:22-122`.

Use the shared dotenv reader’s original binding span and value token, not `partition('=')`; process bindings in stream order and do not fall back to a local value when a winning managed binding is unresolved/private. The tag decodes with UTF-8-sig (Latin-1 fallback after one BOM removal) and calls `DotEnv.parse()` before interpolation (`v0.22.6:hermes_cli/env_loader.py:350–364`; `v0.23.5` same path `:405–417`). **Pinned library grammar (from the review of python-dotenv 1.2.4, not vendored tag code):** `NAME= # comment` yields an empty value, while `NAME=#literal` yields `#literal` (`parser.py:158–167`); the library removes the second leading BOM after the tag strips the first (`parser.py:73`); a NUL in a name is part of that name, not a character to strip. Pins: `v0.22.6:uv.lock:5504–5505`, `v0.23.5:uv.lock:5506–5507`. Until a deciding binding is accurately resolved, hold it and its dependent stamp.

1. Read installed PM roots and actual OS home. Expand ~ on this host. Ignore environment of the upgrader. An absolute path and an undecided browser field suffice. A relative path with unknown historical base cannot be resolved by using staging cwd. Write provable keys; preserve unresolved bindings and warn. Test PM-supplied executable suppressed and args comma/newline split, relative profile withheld. Split proof is C55, not a second browser write. Expand `~` for path tests, not as a blanket rewrite. The tagged executable exclusion first runs `Path(value).expanduser().resolve()` and resolves both PM roots before testing containment; lexical prefix tests miss symlinks. When no exclusion applies the tag preserves the original executable spelling. A profile already absolute after `expanduser` likewise retains its original spelling, including `~` (`v0.22.6`, `v0.23.5` and `v1.0.2:hermes_cli/config_migrations_browser.py:45–67`). Only a relative profile is pinned; leave executable spelling intact unless the PM exclusion decides against it (`v1.0.2:hermes_cli/config_migrations_browser.py:53–66`).

On an unresolved PATH conversion (relative profile needing release cwd, unknown PM roots, or an executable not proved outside them), preserve the source and deciding dotenv bytes/mode and stop this home’s stamp before 52 (at most 51; leave an unstamped home unstamped if no eligible prefix was saved). Report C52 once as completed with data left behind: #52 and all later rungs of this home are owed to Hermes. Never lower an already higher stamp. At 52 or higher later releases do not requeue this rung; #52 is not stamp-independent (`v1.0.2:hermes_cli/config_migrations.py:1067–1069,1103–1113,1145–1148`). An executable inside a proved PM store is the tagged skip, not debt; the stamp can advance. Use `config-browser-paths` in PASSES.md §4: “Browser settings were not fully transferred. Check the browser profile and executable before use. Remaining config migrations were left for Hermes to run at startup.” Report once per home and notice ID per invocation, even if several release pairs preserve the hold; each pair retains its own journal entry.

Residual (C55): Evaluate use before stamp or external effects. Carry proved use only. Where stamping destroys the only evidence, withhold that stamp and dependent scope/receipt writes; if inseparable stop the pair. Never mark Labs by absence. See `config-split-use` in PASSES.md §4.

0.22.6–1.0.2. Datum `config.yaml`, reads home dotenv, former platform settings and environment-specific evidence. `needed`: either retired browser key, admissible env move, or newly provable Camofox use, within gate. `v0.22.6:hermes_cli/config_migrations_browser.py:12–201`; `Z:same:12–208`; `0.22.5__0.22.6.files.md:L38–51`.

1. Work with raw `browser` map else `{}`. Pop `backend`, `extension_control` by membership. `backend:false`/trimmed case-insensitive `off` produces C57 on the successful saved conversion, not on a preimage predicate. The tag removes the old selector and tells the user to disable the `browser` toolset to keep browsing off; it does **not** disable that toolset. Verify the result is in the saved group before queuing it (PASSES.md §4); no output for a held conversion or a rolled-back pair. `v0.22.6:hermes_cli/config_migrations_browser.py:168–177,194–198`; `v1.0.2` same path `:173–185,198–205`. The offline update tail reports the result directly, not by appending the startup notice file. No arbitrary replacement `cloud_provider`.
2. In order move `AGENT_BROWSER_{EXECUTABLE_PATH,PROFILE,ARGS,HEADED,ENGINE}` into `browser.{executable_path,user_data_dir,chromium_args,headed,engine}` respectively. Read scoped dotenv layers, then only recorded launch-home bindings, never ambient shell state; trim. Existing wins except empty/null/[]; `engine:auto` defers; `headed` already decided only for nonnull trimmed true/1/yes. Skip PM store executable. The live release pins a relative profile against its cwd and reports it; offline that deciding path holds #52 as above. Args split comma/newline, strip and omit empties. Headed only `1,true,yes,on` → true; engine only `auto,chrome,lightpanda`, lowercase. No `.env` deletion. E.g. `AGENT_BROWSER_ARGS=a, b` → `[a,b]`; explicit nonempty args win.
3. Record proven pre-split Camofox use in sorted `_left_core_used` before stamp (not a plugin install). On the pre-step raw home, nonempty `browser.cdp_url`/`BROWSER_CDP_URL` or truthy `browser.use_gateway` veto; otherwise a stored `browser.cloud_provider` decides (trimmed lowercase `camofox` only); absent selection requires effective nonempty `CAMOFOX_URL`. Mere `browser.camofox` block is not evidence. `v0.22.6:hermes_cli/left_core_migration.py:219–238`; `Z:hermes_cli/left_core_migration/feature_use.py:99–122`. Set `browser` when changed. Do not consult a past launch or the upgrader’s environment. Apply the C52 and C55 residual predicates only to recorded unresolved evidence. Relative-path first-stamp notice destination changed 1.0.1. `Z:hermes_cli/left_core_migration/rows.py:198; hermes_cli/left_core_migration/migrate.py:127–143`.

Use the tagged `record_core_use` on the same candidate, before stamp. No second save or installation; first stamp is not evidence for the 55 rows.

- Sources and absorbed entries: `v0.22.6:hermes_cli/left_core_migration.py:792–856`; `0.22.5__0.22.6.files.md:L26`; `v0.23.6:hermes_cli/config_migrations.py:816–829,1044–1060`; `hermes_cli/left_core_migration/{homes.py:48–136,platform_use.py:44–79,152–182}`; `1.0.0__1.0.1.files.md:L35`; `0.23.5__0.23.6.files.md:L32`.

### config-rung-53

0.23.1–1.0.2. `agent.clarify_timeout == 3600` → 90; `'3600'` or unstamped user pin stays. `v0.23.1:M:876–881`; `0.23.0__0.23.1.files.md:L32`.

### config-rung-54

0.23.3–1.0.2. Require `prompt_caching.cache_ttl == '5m'` AND local original bytes prove exact template child line under first column-zero top-level `prompt_caching:` mapping. Skip blank/comment lines, stop on next column-zero line, use indent of first real child; match `_TEMPLATE_CACHE_TTL_LINE.fullmatch` on direct children only (optional matching quote around `5m`, spaces/tabs, exact trailing comment `use "1h" for long sessions with pauses between turns`). Delete only `cache_ttl`; bare `5m`, nested lookalike or another section's comment remains user's pin. Stamped-only. Read actual bytes before any 1.0.1 working-copy transformation, not a newly dumped document; older per-rung writes may already have altered comment bytes. `v0.23.3:M:754–813`; `0.23.2__0.23.3.files.md:L116`.

- Absorbs: `0.23.2__0.23.3.files.md:L21`.

### config-rung-55

**Inputs (C55).** Use the installation data, release constants, machine facts and tagged readers specified under `config-rung-52` above. Apply this gate in the same traversal, not a second invocation.

Preserve undecidable rows and their dependent proof. Report `config-split-use` only under PASSES.md §4.

Residual (C55): Evaluate use before stamp or external effects. Carry proved use only. Where stamping destroys the only evidence, withhold that stamp and dependent scope/receipt writes; if inseparable stop the pair. Never mark Labs by absence. See `config-split-use` in PASSES.md §4.

0.23.6–1.0.2. For **stamped** eligible home, visit target's three `left_at=55` rows: DingTalk, WeCom bot, WeCom callback. Use target's home-local effective platform mapping/legacy gateway.json and dotenv; disabled core plugin aliases veto. Evaluate the exact platform use predicates, not mere presence of credentials. New qualifying plugin → `_left_core_used=sorted(set(map(str,existing_list)) | {plugin})`; nonlist treated empty on marking, no reset when no match. Both WeCom rows mark `wecom` only once. No installation or network; an undetermined secret or managed overlay is owed, not affirmative use. Fixture disabled platform with stale credentials → no mark absent other qualifying evidence; two qualifying WeCom rows → `['wecom']`. `v0.23.6:M:816–829; hermes_cli/left_core_migration/rows.py:237–267; hermes_cli/left_core_migration/platform_use.py:44–79,152–182`; `0.23.5__0.23.6.files.md:L32–38`.

Use the tagged `record_core_use` on the same candidate, before stamp. No second save or installation; first stamp is not evidence for the 55 rows.

- Sources and absorbed entries: `v0.22.6:hermes_cli/left_core_migration.py:792–856`; `0.22.5__0.22.6.files.md:L26`; `v0.23.6:hermes_cli/config_migrations.py:816–829,1044–1060`; `hermes_cli/left_core_migration/{homes.py:48–136,platform_use.py:44–79,152–182}`; `1.0.0__1.0.1.files.md:L35`; `hermes_cli/left_core_migration/migrate.py:127–143`.

### config-rung-56

0.23.6–1.0.2. Visit mapping `moa.presets` values AND flat `moa` if it contains `reference_models` (even if presets nonempty). Decode JSON-string reference_models, dict→singleton list, list→itself; invalid/other skip. For each dict slot use target provider/model normalizers, trim/lower/remove `-900k`; iff retirement matches canonical `openai-codex:gpt-5.5` set original slot's `model` to `gpt-6.1-sol`, persist **list** at preset's reference_models. All other fields/slots preserved. No rewrite of decoded container unless matched. `openai:gpt-5.5` stays. Never rewrite primary, orchestrator or all Codex retirements. No substitution by guessed account plan. Unstamped eligible; **not stamp-independent**. Snapshot can undo entire MoA delta with stamp intact: see protected-restore. `v0.23.6:M:836–867; hermes_cli/moa_config.py:161–171; hermes_cli/model_retirement.py:40–61`; `0.23.5__0.23.6.files.md:L40–46,141`.

### config-rung-57

1.0.0–1.0.2. Stamped eligible `delegation.max_iterations == 250` → remove, not zero/null/unlimited sentinel. Numeric 250.0 also matches; `'250'`, null and stamp-57 intentional 250 stay. No change to `max_concurrent_children`. `v1.0.0:M:1049–1067`; `0.23.6__1.0.0.files.md:L29,157`.

### config-mcp-disable-suspicious

Before 0.20.0–1.0.2; actual migration pass epilogue, not versioned, **not** part of the 1.0.1 equal-stamp probe. For mapping `mcp_servers`, validate each dict entry with TO's pure `validate_mcp_server_entry(name,entry)`; if issues set `enabled:false`, keep entire stanza and warn. Needed for persisted change only if not already boolean false. No launches, IO or model-based classification. Rejected stanzas may still be inspected even on an explicitly sub-Hermes-floor direct pass; newer-stamp guard from 0.23.2. `v2026.8.3:hermes_cli/mcp_security.py:121ff`; `Z:C:1208–1215; M:895–930`. First variant scans IOC text and direct shell script network-egress/persistence shapes; 0.23.2 additionally resolves command wrappers using exact argv parser/target regexes (`v0.23.2:hermes_cli/mcp_security.py`, blob `827b21c7fb1`). Fixture: a mapping matching any literal IOC in the target constant → same mapping with `enabled:false`; ordinary stdio server remains unchanged. `git diff fac473c0c03 38bd4059218; git diff 38bd4059218 8365ea42e39; git diff 8365ea42e39 827b21c7fb1; git diff 827b21c7fb1 dcc9cb6c563`; `0.22.5__0.22.6.files.md:L50`.

### config-stamp-advance

Residual (C55): Evaluate use before stamp or external effects. Carry proved use only. Where stamping destroys the only evidence, withhold that stamp and dependent scope/receipt writes; if inseparable stop the pair. Never mark Labs by absence. See `config-split-use` in PASSES.md §4.

Damaged input (C01): the release handles “Unreadable, malformed or wrong root” as follows: Floor read_raw_config returns {} on parse failure while read_user_config_raw raises (`v2026.8.3:hermes_cli/config.py:2933-3017`). Final load can serve memory/newest good; migration rejects FailedConfigRead, not a missing file. See `v1.0.2:hermes_cli/config.py:1186–1205`; the tool applies the target rule: Hold the home byte-identical and name the affected file: no corruption copy, dotenv sanitising, default-based replacement, stamp or other dependent write, even where an early release would leave a side effect. Successful repair leaves no hold; held back: home only on unresolved input (Home config and consumers).

Left for Hermes (C56): On a prefix-stopping failure retain unstamped status or the last successful prefix, not 57. Withhold dependent effects and any false boot receipt so a supported migration or owed boot retry can resume. Earlier continue-and-stamp failures are distinct.

Live-only OTLP identity: no offline installation ID is created, even when persisted exporter settings are enabled. Preserve existing identity. The release derives the OTLP resource identity at exporter startup, which reaches the installation-ID policy (`v0.23.5:gateway/run_startup.py:964–969`, `agent/monitoring/otlp_exporter.py:118–145`). Do not invoke that writer or the exporter from this pass. The final gateway calls the live health exporter (`v1.0.2:gateway/run_startup.py:967–972`); its enable/channel/SDK gates precede startup of metric/diagnostic export and resource construction calls the ID policy (`agent/monitoring/gateway_health_export.py:216–221,247–253,288–315`, `agent/monitoring/otlp_exporter.py:118–123,141–145`). The policy reuses a stored nonblank ID or mints one and attempts a live `save_config`, with an ephemeral fallback (`agent/monitoring/policy.py:17–44`). This is `monitoring.install_id`, not the separate installation-root ID file.

Fresh branch (FRESH.md §3, Files and directories): An absent read never dumps defaults. On actual first save use the target YAML writer and re-evaluate later writers against the staged mapping. From 0.22.6 require real browser moves for unmanaged missing-file adoption; do not infer Labs use from 0.23.6. Coordinate real onboarding and plugin publication from 1.0.1. Require actual topology for multiplex saves.

Before 0.20.0–1.0.2. Existing admissible raw document, current below latest or no key → write target stamp after the eligible pass. Do not create merely because missing; the first-stamp branch above still applies. Checking after an earlier rung failed differs by release. Stamp identifies schema **not proof** that a skipped transformation happened.

|First|Last|Behaviour in addition to §2 target value|
|---|---|---|
|0.20.0|0.20.5|Sanitize `.env` before tolerant version check. Actual read failure can report latest/latest. Nonmapping valid YAML could collapse to `{}`; avoid silent destructive conversion. Every due function rereads/saves individually, final stamp independent of which keys matched. Uncaught rung error prevents ordinary finalization (earlier saves may already exist). `v2026.8.3:C:1813–1843,2124ff; M:671–685`.|
|0.20.6|0.21.0|Full save now refuses unreadable/nonmapping preimage, except valid blank/null. Named sibling sweep follows active. `v2026.8.27:C:3417–3500; hermes_cli/update_cmd.py:229ff`.|
|0.21.1|0.21.3|Strict syntax/root validation **before** sanitizer; tolerant status unchanged; missing → latest/latest; unset key is not explicit bad stamp. `v2026.9.7:C:998–1044,1281–1384`.|
|0.21.4|0.21.4|Catch each rung exception, warn and **continue**, still stamp newest. A later stamp can permanently hide a failed rung. `v2026.9.21:M:731–751; C:1332–1408`.|
|0.21.5|0.23.1|Absent key gets only legacy set; explicit invalid is not absent. Continue and stamp latest after caught failure. 0.22.1 adds independent #46/#50 inside pass; 0.22.6 first-stamp/browser paths. `v2026.9.24:M:759–793`; `v0.22.1:M:874–898`; `v0.22.6:V:78–113`.|
|0.23.2|1.0.0|Stop disk ladder at first failed N. Explicit stamp becomes `max(start,N−1)` only if advanced; unstamped failure remains unstamped. Keep successful prefix, report/retry; do not roll it all back as a generic engine exception. Newer file skips ladder/security sweep. `v0.23.2:M:953–1000`; `Z:C:1186–1218`. 1.0.0 `--ignore-user-config` before all effects.|
|1.0.1|1.0.2|One raw read under lock, private per-rung deepcopies; roll back candidate/results/effects on exception. If kept, canonicalize and strip with previous working doc's explicit paths after each changed step. At end apply security disables and run successful queued effects in order, even after later failure. Effect failures warn, **not** failed rung. One full YAML save iff final differs; equality probe config-only no effects, for 46/50, including active, siblings, boot and Docker. No intermediate files proving success; `v1.0.1:M:64–110,1116–1188`; `Z:C:1160–1244`.|

Fixture transition stamp 44 with failing #45 at 0.21.4 → final 45 plus warning if final save succeeds. At 0.23.2, start 44 and fail #46 → keep #45 and stamp 45, no later effects. Current 57 with clean #46/50 does not cause a write solely for equality. Absorbs `0.20.0__0.20.1.files.md:L50`, `0.21.0__0.21.1.files.md:L52`, `0.21.3__0.21.4.files.md:L38`, `0.21.4__0.21.5.md:L72,80`, `1.0.0__1.0.1.files.md:L30–38`, `1.0.1__1.0.2.md:L71,77,97`.

- Absorbs: `0.21.4__0.21.5.md:L26`; `0.23.2__0.23.3.files.md:L21`.

### config-turns-canonicalize

Before 0.20.0–1.0.2. Effective load normalizes in memory; actual raw save persists. Copy agent mapping; root `max_turns` moves to `agent.max_turns` **only if nested key absent**, then pop root even if nested null. Do not coerce duration, expand references or inject schema default for missing key. Through 0.21.4 normalizer always assigned agent, so empty section can appear; from 0.21.5 sparse case no new `agent:{}`. Through 1.0.0 uses `dict(agent or {})` (can fail for malformed values); 1.0.1 section_mapping treats non-dict as `{}` and explicit-path protection no longer pins malformed scalar at mapping-valued default. Fixture root 20, nested 8 → no root and nested 8. `v2026.8.3:C:2830–2858`; `v2026.9.24:C:1828–1838`; `Z:C:1487–1501,1538–1555`; `1.0.0__1.0.1.files.md:L40`.

- Absorbs: `0.23.2__0.23.3.files.md:L21`.

### config-model-canonicalize

Before 0.20.0–1.0.2, load then actual save, after turns canonicalization. Needed if target pure normalizer on raw doc differs AND a persisting path runs. No forced rewrite from merely reading defaults/expanding env. Per-provider compatibility view is **not** an instruction to rewrite every `providers` record.

|First|Last|Algorithm delta/source|
|---|---|---|
|0.20.0|0.20.1|Fast return unless any truthy root `provider/base_url/context_length/api_base`, or model dict has truthy `api_base/model/name`. Wrap truthy scalar model as `{default:old}` else `{}`. Root `provider/base_url/context_length` fill only falsy nested destination, then pop all three. Root then nested `api_base` fallback to `model.base_url`, remove aliases. If no truthy default promote truthy `model.model` or `model.name`, then remove redundant model/name if default truthy. `v2026.8.3:C:2746–2827`.|
|0.20.2|0.21.3|Additionally trigger on dict-valued `model.default/model/name`. Before folding roots, in that order flatten each dict to trimmed `str(inner.model or inner.default or '')`, adopt trimmed inner provider only if outer blank or literally `auto`. Drop extra inner fields. `v2026.8.16:C:2872–2982`.|
|0.21.4|1.0.2|Nonnull non-string outer provider independently triggers; after root folding coerce nonnull provider to stripped string. No empty key inserted when absent/null. Warn about unsupported nested extras in later tags without changing result. `v2026.9.21:C:1766–1848`; `Z:hermes_cli/config_model_section.py:12–103`.|

Fixture `{model:{provider:auto,name:{provider:p,model:' M '}}}` → `{model:{provider:p,default:M}}` since 0.20.2; `{model:{provider:2}}` → provider `'2'` since 0.21.4. Unknown plugin/provider aliases stay unknown, never resolve online. Absorbs `0.20.1__0.20.2.files.md:L48–50`, `0.21.3__0.21.4.files.md:L40`, `1.0.0__1.0.1.files.md:L40`.

- Absorbs: `0.23.2__0.23.3.files.md:L21`.

### config-model-snapshot-restore

0.21.1–1.0.2. Conditional post-tail conversion result, not a periodic oldest/newest backup repair. Both maps must parse; read the tool’s `config.yaml` preimage for this same home at the beginning of this release pair, not the invocation-wide original or a snapshot-file lookup. For `model.{provider,default,base_url,api_key}` and **entire** `moa`, snapshot value not in `(None,'',{},[])` and unequal to live → set only that path in live document to snapshot value (recreate parent mapping if necessary); atomic write once. All other changes incl stamp retained. No action when live missing or unreadable. `v2026.9.7:hermes_cli/backup.py:1378–1452`; `Z:hermes_cli/backup.py:1681–1787; U:83–145`. Design reason to pull in: on legal upgrade with eligible #56 and known preimage it changes the normal output. Fixture start 55 with sole old Codex advisor, snapshot preimage, run #56 and advance then safety net → **56 and `gpt-5.5`**, not a failed #56 or invitation to rerun it. For a tagged run without a matching snapshot the guard does not run; the tool instead has this pair’s preimage by design. Never use a historic snapshot file. Absorbs `0.23.5__0.23.6.files.md:L141`.

## 4. Order within the area

1. The release’s pre-update quick snapshots precede this tail. See [WRITERS](WRITERS.md#updater-pre-update-snapshots--writer-inventory-and-exclusion) for the separate snapshot creation/pruning exclusion. `protected-model` reads the tool’s pair-start preimage, and does not read or write a quick snapshot. Docker/boot preimages, config-backup relocation and permission passes are separate and do not create the updater snapshot.
2. Active home first. `config-first-stamp` missing-home special case before stamp shortcut; strict raw validation as applicable; credentials area's `.env` sanitizer on migration entry. Check explicit floor/newer/ignore conditions. Run `config-rung-12`, `config-rung-13`, `config-rung-14`, `config-rung-15`, `config-rung-16`, `config-rung-17`, `config-rung-21`, `config-rung-23`, `config-rung-25`, `config-rung-29`, `config-rung-31`, `config-rung-32`, `config-rung-33`, `config-rung-34`, `config-rung-35`, `config-rung-36`, `config-rung-37`, `config-rung-38`, `config-rung-39`, `config-rung-40`, `config-rung-41`, `config-rung-42`, `config-rung-43`, `config-rung-44`, `config-rung-45`, `config-rung-46`, `config-rung-47`, `config-rung-48`, `config-rung-49`, `config-rung-50`, `config-rung-51`, `config-rung-52`, `config-rung-53`, `config-rung-54`, `config-rung-55`, `config-rung-56`, `config-rung-57` in this order, only target's eligible members. #15 dropped before 1.0.2. Then `config-mcp-disable-suspicious`, successful deferred effects, `config-stamp-advance`. `config-turns-canonicalize` then `config-model-canonicalize` on every persisting save; not an extra dump when nothing changed. An outgoing first stamped save uses `config-first-stamp` before serialization. Prior to 1.0.1 perform canonicalization/sparse-save between individual persisting rungs; later use private working states and one physical save.
3. Sibling sweep **introduced 0.20.6**, not before. Through 0.21.5 enumerate named profile dirs, skip active/current/missing config, noninteractive quiet scoped pass, isolate exceptions; from 0.21.6 also visit root default if invoked from named, skip resolved active, sort valid named dirs except `default`. Missing sibling config not a reason for sweep to create one. Through 1.0.0 ordinary sibling gate requires behind; 1.0.1 equality probe as described. Reset override in finally, never share active profile's env. Data-tool each-home scope models all surfaces, not a pre-0.20.6 claim of fleet update. `v2026.8.27:hermes_cli/update_cmd.py:229ff`; `v0.21.6:U:31–68; hermes_cli/backup.py:1892–1923`; `Z:U:31–80,170–293`. After both passes `config-model-snapshot-restore` for active and corresponding siblings, not just active.
4. Boot-specific `step_migrate_config` from 0.21.6: skip current/below-Hermes-floor, later allow unstamped with provably movable browser env (0.22.6), later probe current (1.0.1). On actual pass copy existing config + `.env` via UTC loose family; restore on exception/nonadvance, but from 0.23.2 keep prefix on reported failed rung and remove unchanged retry preimages. `v0.21.6:hermes_cli/post_update.py:28–102`; `Z:hermes_cli/post_update.py:28–151`. Docker historically skips unstamped, then 0.21.5 explicitly supports unversioned via its own gate. Entry paths are alternatives, not a mandate to generate multiple sets of preimages after already settled.

**Persistence contract (every release)**. Always compare against **TO's own** `DEFAULT_CONFIG` (`git show $tag:hermes_cli/config_defaults.py`); never copy all TO defaults into the raw document. A semantic equality to a default is not a reason to drop an existing authored path. `_persist_migration` uses whole raw desired document, not a merge overlay resurrecting popped keys. Full managed config refuses, managed leaves stripped if appropriate, preserve `${…}` template strings instead of materializing expanded secrets. Re-read explicit raw paths before normalization; for changed assembled document recursively strip implicit default-equal leaves and subtrees reduced to nothing, retain original explicit leaf paths and `_config_version`, even if equal to target's default. Newly proposed value at a **new path** equal to schema default may disappear. Empty mappings compared as values; don't prune all author-supplied empty sections generically. `get_missing_config_fields()` only contributes to reports. Do not compare final YAML to `load_config()`'s merged view.

|First|Last|What a migration save leaves on disk|
|---|---|---|
|0.20.0|0.21.3|PyYAML safe/C safe reader (`v2026.8.13:utils.py:760–782` prefers `CSafeLoader`, otherwise `SafeLoader`), full `yaml.dump` using indented sequence dumper, block style, Unicode, `sort_keys=False`: iteration order of normalized mapping, **not** original comments, scalar styles, blanks or anchor spelling. Append generated security comment if no security or redact_secrets null/missing, fallback comment if no valid fallback mapping/list entry with provider and model. This can happen on every full write; dotted-key round-trip editor isn't the migration writer. `None` doubles as omit sentinel; explicit null child may disappear even when unrelated. `v2026.8.3:C:2698–2743,3505–3618`; `v2026.8.16:C:3730–3843`; `v2026.9.7:C:1711–1729,2307–2346`.|
|0.21.4|0.21.4|Same presentation loss and sparse values, now derive explicit paths from fail-closed raw reread. `v2026.9.21:C:2372–2413`.|
|0.21.5|0.21.5|PyYAML read (duplicate keys last wins), **ruamel round-trip** write (duplicates allowed in rt loader), update retained nodes/order/comments/quotes in place; only missing/blank target gets generated example comments. Distinct drop sentinel retains authored null; absent `agent` no longer grows `{}` solely from normalization. `v2026.9.24:C:1709–1730,1828–1843,2406–2448; utils.py:442–461,538ff`.|
|0.21.6|0.23.6|ruamel **safe YAML 1.1** reader (C if available, pure fallback on error); duplicate mapping keys rejected, including pure retry. Do not collapse to last wins; before even dotenv sanitize in strict pass. `y/n` can differ from PyYAML. Round-trip YAML with retained quotes/order/comments/blank lines on unaffected nodes, recursive map/list reconciliation (bool/int distinct), append new keys, delete omitted paths, truncate sequences, indent mapping 2/sequence 4/offset 2, Unicode, very wide lines. No promise about deleted node comments. Use full intentional replacement, not generic writer refusing omitted paths. `v0.21.6:hermes_yaml.py:15–38,89–98; utils.py:442–458,511–587; C:2456–2500`; `v0.22.6:C:2366–2411`.|
|1.0.0|1.0.0|Same sparse round-trip, better comment ownership on delete/empty/refill and preserving following-section comments; no wholesale reformat. `v1.0.0:utils/files.py:571–714,802–867`; `git show 2d54ad82633`.|
|1.0.1|1.0.2|Same YAML policy, stricter failed/blank-read overwrite guard, reject scalar-as-authored mapping path; stamp/effects single-write. Pre-shrink backup hook before replace. `v1.0.1:C:2150–2194`; `Z:C:1487–1537,2138–2185; hermes_yaml.py:70ff,181ff`. No newly written `display.answer_wrap` merely because 1.0.2 declares default `word`.|

### Full-save pre-shrink snapshot — tagged facts, no pass assignment

First at **1.0.1**: 0.23.5, 0.23.6 and 1.0.0 go straight from first-stamp bookkeeping to atomic replace, without this hook (`v0.23.5:hermes_cli/config.py:2299–2304`; `v0.23.6` same path `:2291–2296`; `v1.0.0` `:2271–2276`). At 1.0.1 and 1.0.2 the full `save_config` calls it after the read/overwrite guard and first-stamp bookkeeping but before `EmptyConfigRead.carry` and atomic replace. Pass the canonicalized existing raw mapping and the normalized proposed mapping (after managed stripping, rebasing, env template carry and optional default stripping), not on-disk YAML line counts or a merged-default view (`v1.0.1:hermes_cli/config.py:2163–2188`; `v1.0.2` same path `:2151–2176`). `_persist_migration` reaches this writer for a changed file-tooling config, not an unchanged/refused or in-memory path (`v1.0.2:hermes_cli/config.py:1125–1138`, `config_migrations.py:97–110`).

Gate: existing mapping truthy, original file size **at least 1024 bytes**, and `dropped = set(existing) - set(proposed)` nonempty; back up if `dropped` contains any of `model`, `plugins`, `delegation`, or `2 * len(dropped) >= len(existing)`. Added keys do not offset the removed keys. Shrinking a section without removing its root does not count, even if the bytes shrink substantially (`v1.0.1` and `v1.0.2:hermes_cli/config_backups.py:21–24,89–93,113–127`).

Result: copy the pre-save source to `<config parent>/backups/config/config.yaml.pre-shrink.<local YYYYMMDD-HHMMSS>` through `backup_config` (same source basename, `copy2`, then tagged permission tightening). It sweeps recognized loose legacy backups and drops other-access bits on existing nonlinks before comparison. Skip without file tooling, if source missing/empty, if identical in bytes to the newest same-reason backup, or if the destination already exists/is a link (no suffix or overwrite). On a new successful copy keep it and the preceding four newest-by-name `pre-shrink` backups; do not apply the separate `good` size exception. OSError is logged and returns `None`; the full save ignores that result and still attempts replacement. Earlier work in the helper may already have occurred; this is not a save rollback or a promise of a backup (`v1.0.2:hermes_cli/config_backups.py:21–43,46–86,96–110`, `hermes_cli/config.py:483–492,2171–2176`).

Ladder-only deletion census (supported targets): **#12** directly removes at most **one root key**, `custom_providers`, and only on a successful carry to `providers` (`v2026.8.13:hermes_cli/config_migrations.py:131–138`; `v1.0.2` same path `:192–200,235–244,933–935`). No numbered rung directly removes `model`, `plugins` or `delegation`; e.g., #52 deletes children but puts `browser` back, and #57 deletes only `delegation.max_iterations` (`v1.0.2:hermes_cli/config_migrations_browser.py:170–189,198–205`; `config_migrations.py:145–158,1082–1090`). One drop **can** meet the half test when the canonical preimage has only one or two keys, even when `providers` is added and the file is padded past the byte threshold. Do not promote the ladder's one-key direct-deletion bound to a bound on the final save: managed stripping, canonicalization and sparse normalization are separate, even where normalization runs on a private rung result. For example, managed stripping can remove a whole anchor if its root key is pinned. Legacy root `max_turns` and up to four root model aliases (`provider`, `base_url`, `context_length`, `api_base`) can be removed by canonicalization, but these aliases already disappear from the hook's **canonical** preimage. Missing whole branches or stripped default-only subtrees can alter the final top-level difference; compare the actual save arguments rather than inferring the hook from rung numbers. `v1.0.2:hermes_cli/config.py:1340–1351,1488–1525,1538–1553,2112–2123,2151–2174`, `config_model_section.py:36–50,74–93`. This inventory does not select or assign an offline backup writer.

**Pair-spec crosswalk (absorbs).** These are alternate names for the same per-rung changes, stamp epilogue, per-save canonicalizers, backup and profile dispatch above, not dozens of independent implementations of “migrate config”. In the following ascending registry ranges, each spec's line labeled `vN`/`#N` belongs to `config-rung-N`; lines labeled start/sweep/stamp/write belong to the named dispatcher, backup, stamp or canonicalization entries.

|Spec entries|What is covered|
|---|---|
|`0.20.0__0.20.1.files.md:L22–27,L50,L69–83`; `0.20.1__0.20.2.files.md:L24–35,L48–50,L67–86`|#34 then #35–37, whole-file saves and model aliases.|
|`0.20.2__0.20.3.md:L88–106`; `0.20.3__0.20.4.md:L96–114`; `0.20.4__0.20.5.md:L59–79`; `0.20.5__0.20.6.files.md:L58–59,L70–90`|Inherited rungs, #38/#39, drop #15, strict writer, sibling dispatch.|
|`0.20.6__0.21.0.files.md:L65–84`; `0.21.0__0.21.1.files.md:L31–53,L77–98`; `0.21.1__0.21.2.md:L29–43,L87,L100,L110–136`|#40/#41, protected restore, #42, relocation and new backup names.|
|`0.21.2__0.21.3.md:L63–64,L90–119`; `0.21.3__0.21.4.files.md:L38–43,L63–94`; `0.21.4__0.21.5.md:L72–73,L80,L94–116,L184`|#43–46, canonicalization, failure/unstamped policy, default-stripping.|
|`0.21.5__0.21.6.files.md:L35–52,L63–68,L76,L91–122`; `0.21.6__0.21.7.md:L55–78`; `0.21.7__0.22.0.md:L72–95`; `0.22.0__0.22.2.md:L40–56`|#47–50 and unchanged hotfix-branch ladder; Docker/boot copies, parser change.|
|`0.22.2__0.22.1.files.md:L33–51`; `0.22.1__0.22.3.files.md:L28–44`; `0.22.3__0.22.4.md:L54–68`; `0.22.4__0.22.5.md:L53–68`|#51 with #46/#50 independent in entered pass, backup snapshot/relocation, sparse writer.|
|`0.22.5__0.22.6.files.md:L38–55`; `0.22.6__0.22.7.md:L5,L11`; `0.22.7__0.23.0.md:L19`; `0.23.0__0.23.1.files.md:L32–34`|#52, missing/first stamp, roster/boot/backup and #53.|
|`0.23.1__0.23.2.files.md:L38–42`; `0.23.2__0.23.3.files.md:L23–29,L41`; `0.23.3__0.23.4.md:L37`; `0.23.4__0.23.5.md:L61–96`|#44/#48 grouping, float #46, failure prefix, secure backups, #54; 0.23.4 marked `runs-elsewhere` home skips boot dispatch before lock; **not** a new YAML rung.|
|`0.23.5__0.23.6.files.md:L32–46,L57,L78–110,L141`; `0.23.6__1.0.0.files.md:L29–46,L62–102`; `1.0.0__1.0.1.files.md:L30–42,L66–105`; `1.0.1__1.0.2.md:L112–155,L176–180`|#55–57, first-stamp exclusion, protected MoA reversal, single-write/conditional equal-stamp replay, no 1.0.2 bump.|

Cross-area prerequisites (base = target state declarations before their deferred indexes; a dependency never authorizes creating an unused store):

|Consumer|Input|Phase / condition|
|---|---|---|
|config-first-stamp, config-rung-52, config-rung-55|credentials dotenv, gateway platform config; split-use registry|After appropriate dotenv preparation; read original config/eligibility **before** publishing a stamp, not result of left-core installation. `v0.22.6:hermes_cli/config_migrations_browser.py:12–201`; `v1.0.2:hermes_cli/left_core_migration/migrate.py:130–143`.|
|config-rung-13, config-rung-49, config-stamp-advance|credentials dotenv|After dotenv-normalize-lines at the tagged migration-entry position. #13 empties, #49 deletes; #49 effects precede final commit from 1.0.1. `v2026.8.3:hermes_cli/config_migrations.py:146–163`; `v1.0.2` same `:731–752`; `v1.0.1:hermes_cli/config.py:1218–1226`.|
|config-rung-21, config-rung-45|home-layout discovered plugin trees/toolsets|Use known original installed metadata; never run third-party code or seed plugins. `v2026.8.3:hermes_cli/config_migrations.py:311–380`; `v1.0.1:hermes_cli/config_migrations.py:637ff`.|
|config-rung-41|home-layout profile identity and SOUL|After qualifying original config rung gate, before stamp, no ordering with sibling's own stamp. `v1.0.1:hermes_cli/config_migrations.py:607–634`.|
|config-model-snapshot-restore|home-layout update snapshot|After config pass; must be this update's preimage, not newest arbitrary snapshot. `v1.0.2:hermes_cli/backup.py:1647–1678,1706–1786`.|

## 5. Membership table

Each cell holds the first release of the variant that the migration to that target performs. Blank means not performed on admissible data at that target (even if a below-floor body survives in source).

|Routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|config-first-stamp|||||||||||||||||||||0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.23.6|0.23.6|1.0.1|1.0.1|
|config-backups-relocate|||||||||0.21.2|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|config-backups-permissions|||||||||||||||||||||||||0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|config-rung-12|0.20.0|0.20.2|0.20.2|0.20.2|0.20.5|0.20.5|0.20.5|0.20.5|0.21.2|0.21.2|0.21.4|0.21.4|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|config-rung-13|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0||||||||||||||||||||||
|config-rung-14|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|config-rung-15|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0||||||||||||||||||||||||||||
|config-rung-16|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|config-rung-17|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|config-rung-21|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0||||||||||||||||||||||
|config-rung-23|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0||||||||||||||||||||||
|config-rung-25|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0||||||||||||||||||||||
|config-rung-29|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|config-rung-31|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0||||||||||||||||||||||
|config-rung-32|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0||||||||||||||||||||||
|config-rung-33|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|config-rung-34|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.3|0.21.3|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|
|config-rung-35||0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|
|config-rung-36||0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|
|config-rung-37||0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|
|config-rung-38|||||0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|0.20.5|
|config-rung-39||||||0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|
|config-rung-40||||||||0.21.1|0.21.1|0.21.1|0.21.1|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|
|config-rung-41||||||||0.21.1|0.21.1|0.21.1|0.21.4|0.21.5|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|1.0.1|1.0.1|
|config-rung-42|||||||||0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|
|config-rung-43||||||||||0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|
|config-rung-44||||||||||0.21.3|0.21.3|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|config-rung-45|||||||||||0.21.4|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|
|config-rung-46||||||||||||0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|1.0.1|1.0.1|
|config-rung-47|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|config-rung-48|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|config-rung-49|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.23.5|0.23.5|0.23.5|1.0.1|1.0.1|
|config-rung-50|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|1.0.1|1.0.1|
|config-rung-51|||||||||||||||||0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|
|config-rung-52|||||||||||||||||||||0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|config-rung-53||||||||||||||||||||||||0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|
|config-rung-54||||||||||||||||||||||||||0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|1.0.1|1.0.1|
|config-rung-55|||||||||||||||||||||||||||||0.23.6|0.23.6|0.23.6|0.23.6|
|config-rung-56|||||||||||||||||||||||||||||0.23.6|0.23.6|0.23.6|0.23.6|
|config-rung-57||||||||||||||||||||||||||||||1.0.0|1.0.0|1.0.0|
|config-mcp-disable-suspicious|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|config-stamp-advance|0.20.1|0.20.2|0.20.2|0.20.2|0.20.5|0.20.6|0.20.6|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.6|0.21.6|0.21.6|0.22.1|0.22.1|0.22.1|0.22.1|0.22.6|0.22.6|0.22.6|0.23.1|0.23.2|0.23.3|0.23.3|0.23.3|0.23.6|1.0.0|1.0.1|1.0.1|
|config-turns-canonicalize|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|1.0.1|1.0.1|
|config-model-canonicalize|0.20.0|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|config-model-snapshot-restore||||||||0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|

## 6. Left to Hermes

|Class / verdict|Data effect, continuing coverage and dependencies at 1.0.2|
|---|---|
|Recovery / **pull in** `config-model-snapshot-restore`|Ordinarily safety-net recovery is left; here an actual protected-value restore after #56 reverses a legitimate conversion. Only the protected paths from this home’s pair-start preimage are candidates. No snapshot file is needed by the tool. `Z:hermes_cli/backup.py:1706–1787`.|
|Recovery / **leave**|Last-known-good on broken config: effective read uses memory cache or newest `good` parseable mapping (no scan backwards through stale backups); warn, do not overwrite live YAML from defaults. Still accepts old copy; no successful parse-dependent conversion can run until repaired. `Z:C:1912–1937; B:130–153`.|
|Successful effective load / **pull in** `config-backups-relocate`, `config-backups-permissions`|Whole tagged `good` backup unit from 0.21.3 (see §3). Never turn explicit backup, failed YAML fallback or an unassigned updater snapshot into another load or save.|
|Recovery / **leave**|Explicit restore and boot failure recovery use actual eligible images. The separate updater quick/full creation and pruning are excluded; see [WRITERS](WRITERS.md#updater-pre-update-snapshots--writer-inventory-and-exclusion); do not conflate this with `config-backups` dedup and pruning.|
|Opt-in / **leave**|Explicit xAI replacement/doctor action; not a blanket rename of user-selected primary/fallback/auxiliary ids. Current report and optional `apply_migration` still support their own retired model table; a stale selection can fail inference but no catalogue step needs a guessed model/plan. `Z:hermes_cli/xai_retirement.py:52ff,127–169; hermes_cli/doctor_config.py:814–839`.|
|Release files / leave|Explicit template provisioning is not implied by absence. Runtime defaults work without this file (`Z:C:495–509`).|
|Conditional evidence|Only `config-connections`, `config-browser-paths`, `config-split-use` apply. Preserve the affected evidence before a stamp can close a gate. Raw provider conversion, plugin directory enumeration, personality comparison and home Vercel cleanup do not need a live registry. `Z:M:637–679,731–752; hermes_cli/config_migrations_browser.py:22–78; V:86–129`.|

The only user-facing notices for this area are `config-connections`, `config-browser-paths`, `config-split-use` (PASSES.md §4). Apply the listed predicates, not mere file presence.

## 7. Capabilities and engine gaps

No SQL. Need versioned PyYAML + ruamel YAML 1.1 safe reader/round-trip emitter and historical default tables; engine-wide duplicate-allowed verification is insufficient from 0.21.6. `HomeView` lacks lstat/is_symlink, mode/chmod, uid/gid, copy2 timestamps, overwrite-existing move, mkdir-only, and a guaranteed original-byte view separate from stage. Needed for backup relocation/security, literal #54 proof, curator dir, aliases and pre-update protected settings. Do not substitute `is_file` for non-symlink. `Step.datum` represents one path, whereas a single rung may read/write sibling homes, SOUL, env and notices; `needed`/`apply` cannot share a per-pass original stamp, private working document, effects queue, or protected-key preimage. Capture these per home/pair, distinguish no key from explicit zero and derive current-update snapshot lineage. For per-rung `verify` after all steps check final composition (#36→#57, #56→restore) rather than asserting intermediate values survived. A failed config rung with committed prefix/owed work is **not** an engine transaction exception. No primary-process `os.environ`, FHS search, plugins, shell or network. `upgrade-tool/src/hermes_upgrade/engine/api.py:28–105,137–165,181–192`; DESIGN §§4–6.

## 8. Unknowns

- UNKNOWN: which concurrent real update emitted which snapshot/notice or had backup disabled, original launch cwd/host, PM roots, live env, effective externally managed secrets and plugin-only toolset resolution, unless installation supplies reliable evidence. Snapshot age or lexical newest is not run identity.
- UNKNOWN: an unstamped user's actual source release; recent authorship cannot be inferred from old-looking choices. Do not confuse an earlier tool-created stamp with the original input to the same pass. Exact original order of independent effective loads/backup calls, hence number and local-clock filenames of byte-identical/colliding backups, is not inferable from a stopped home.
- UNKNOWN: exhaustive transitive differences in platform/plugin allowlists for #45 and byte-for-byte serialization on exotic YAML tags, anchors, permission errors or damaged inputs. No live differential runs under the read-only research contract. For #12's normalized provider fields and #49's multiline-removal boundary see the verified variants above.
