# File writers by target release

## 1. Summary

| File / family | Spans (DATA order) | Writer | Reproducible | Evidence |
|---|---|---|---|---|
| `config.yaml` | floor–0.21.4 / 0.21.5 / 0.21.6–end | PyYAML dump / ruamel bridge / ruamel 1.1 editor | partly | source + G, limited early emitter |
| `config.yaml` backups | floor / 0.21.2 / 0.21.3 / 0.23.2 / 1.0.1 | copy, move, prune | partly | source + G |
| `profiles/hermes-setup/profile.yaml` | 0.21.5 | PyYAML dump | yes | source |
| `.env` incl. profile seed | floor–end; special deletion 0.23.5+ | literal, line and binding edits | yes | source + G seed |
| `relay-plugins.toml` | 0.21.4+ | tomli-w or local emitter | partly | source |
| `SOUL.md` | floor / 0.21.0 / 0.21.1+ | literal or regex | yes | source + G stock |
| `auth.json`, `.corrupt` copy | floor–0.21.2 / 0.21.3+ | JSON + UTC | partly | source |
| `.anthropic_oauth.json` | 0.21.1–0.21.2 / 0.21.3+ | singleton JSON or unlink | yes | source |
| `cache/oauth_heal_clean.json` | 0.21.2 / 0.21.4 / 0.21.6 | stat signatures JSON | partly | source |
| `shared/nous_auth.json` | floor–0.21.2 / 0.21.3+ | sorted JSON + UTC | partly | source |
| `mcp-tokens/*.client.json` | 0.20.2+ | SDK projection + JSON | partly | source |
| `mcp-tokens/*.json`, `*.client-binding.json` | 0.21.3+ / 1.0.1+ | raw JSON edit / evidence | yes | source |
| `{platforms/,}pairing/*.json` | floor–end | shallow merge + JSON | yes | source |
| `cron/jobs.json` | floor / 0.20.1+ | JSON + time | partly | source + G |
| `cron/suggestions.json` | floor–0.21.2 / 0.21.3+ | JSON + time | partly | source |
| `cron/bot_chat_pending/*.json` | 0.21.4+ | JSON disposition | yes | source |
| `cron/{persisted_error_recoveries,timezone_migration_catchups}.jsonl` | 0.20.3+ / 0.21.1+ | clocked append | partly | source |
| `sessions/sessions.json` | floor–0.21.2 / 0.21.3+ | JSON mirror or filter | partly | source |
| `gateway_state.json` | floor / 0.23.6+ | seed or compact edit | partly | source |
| `.multiplex_opt_out_rewritten` | 0.21.5+ | literal / unlink | yes | source |
| `plugins/.install-metadata.json` | 0.21.6+ | sorted JSON | yes | source |
| `cache/left-core*`, default-plugin markers | 0.21.6 / 0.22.6 / 0.23.6 | marker / JSONL | partly | source |
| `skills/.bundled_manifest` | floor / 0.20.5 / 0.21.1 | sorted lines | yes | source |
| `skills/.sync_state` | floor–0.21.5 | sorted JSON | yes | source |
| `checkpoints/store/info/exclude` | 0.23.0+ | literal lines | yes | source |
| `plugin-data/hermes-achievements/{scan_snapshot,scan_checkpoint,state}.json` | 0.20.4 / 0.21.6 | text copies | yes | source |
| `cache/schema_columns.json` | 0.20.1+ | JSON from SQL | yes | source + G |
| Checkpoint, Desktop plugin, model trees; vault/proxy | see §2 | moves or metadata only | partly | source |

Floor = 0.20.0, end = 1.0.2. A slash separates variants or start points; ranges are inclusive, **0.22.2 precedes 0.22.1** (see §3). Floor is a reference, not a TO. G means golden bytes tested, not every branch; §4 gives the exact scope. “Yes” assumes the eligible operation and its ordered data are known. “Partly” includes clock, deployment, dependency, or policy inputs not determined by the file. Source references for each row follow in §2. No live application was run.

## 2. Files and write boundaries

Read [PASSES §1–2](PASSES.md#1-pass-list) and the linked area routines for the input predicates, value conversions and order. The tables here select the **writer**, not a second migration schedule. Scope is the ordinary file backend, per owning home unless noted. Do not write just because a serializer would change bytes. Preserve raw bytes and mode on a read, apart from an explicit permission pass. Distinguish a logical save from a physical commit: later steps can observe an intermediate file or a backup of it.

**Notation for all tables.** Text means UTF-8, no BOM added, Python text-mode newline translation (LF on the measured host; normally CRLF on Windows). “+LF” means one explicit `\n` before that translation. Plain `write_text`/append truncates/appends in place, retaining existing mode, new ordinary file 0666 less umask. Temp means adjacent private `mkstemp` (normally 0600) then replacement. Modes are POSIX success paths, not promises about Windows ACLs. No header, extra LF, sibling, sorting, default injection or comment preservation unless stated. A replacement discards old lexical formatting unless it is an editor/copy. JSON codes below refer to Python stdlib `json`, not a library with its own float, escape or key order rules.

| Code | `indent`, `ensure_ascii`, separators, final newline | Implementation / example |
|---|---|---|
| A | 2, true, `(',', ': ')`, none | `v2026.8.3:cron/jobs.py:1085` |
| U | 2, false, `(',', ': ')`, none | `v2026.8.13:cron/jobs.py:1293` |
| J | U via `atomic_json_write`; from 0.21.3 retry **whole** document as A on UnicodeEncodeError | `v2026.8.3:utils.py:174`, `v2026.9.7:utils.py:220`, `v2026.9.14:utils.py:282`, `v0.23.2:utils/files.py:434`, `v1.0.2:utils/files.py:493` |
| D | None, true, `(', ', ': ')`, none | `v1.0.2:persistence/sqlite/_schema.py:838` |

`sort_keys=False` unless **sorted** (recursive `True`); assignments to present names keep position, new names append in execution order. No input comments survive a JSON dump. J uses temp, flush/fsync, atomic replace, existing bits if no mode supplied, otherwise the requested mode; directory fsync when requested. `atomic_write_text` defaults to temp bits on **replacement**, not preservation. On **creation** without explicit mode shared `_atomic_write` leaves temp bits through 0.21.2, then uses ordinary `0666 & ~umask` from 0.21.3 (`v2026.9.14:utils.py:71–87,216–233`, `v1.0.2:utils/files.py:132–148,441–455,462–481`). This distinction matters for missing `.sync_state`, profile metadata and raw config; explicit private mode overrides it. See `v2026.8.3:utils.py:139`, `v2026.9.7:utils.py:177`, `v2026.9.14:utils.py:216`, `v0.21.6:utils.py:215`, `v0.23.2:utils/files.py:361`, `v1.0.2:utils/files.py:419`. The YAML helpers request mode preservation. A subsequent `_secure_file` requests 0600, subject to managed/container/chmod exemptions (`v2026.8.3:hermes_cli/config.py:822`, `v2026.9.21:hermes_cli/config.py:568`, `v1.0.2:hermes_cli/config.py:483`). Do not carry the old mode unconditionally.

### `config.yaml`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–0.21.0 | `_persist_migration` → `save_config` → `atomic_yaml_write` (P, §4). Changed rungs persist separately; reread for final version if behind. Generated help appended on each qualifying full save. | `v2026.8.3:hermes_cli/config.py:2124,2367,3505–3616`, `v2026.8.3:utils.py:287–354`, `v2026.8.13:utils.py:475–542` |
| 0.21.1–0.21.4 | Same P, helper now `_commented_sections_for_save`. Raw protected-model restoration uses P **without** help or full-save stripping. | `v2026.9.7:hermes_cli/config.py:1281,1376,2295–2345`, `v2026.9.7:utils.py:247–275`, `v2026.9.7:hermes_cli/backup.py:1413–1443` |
| 0.21.5 | `atomic_config_write` → `atomic_roundtrip_yaml_save` (B). PyYAML semantics for data; ruamel 0.18.17 for layout. Help only for creation/whitespace-only file. Protected model goes through this editor too. | `v2026.9.24:hermes_cli/config.py:2016,2394–2447`, `v2026.9.24:utils.py:439–467,520–596`, `v2026.9.24:hermes_cli/backup.py:1538` |
| 0.21.6–0.22.5 | `save_config` → `atomic_config_replace` (omissions deliberate); raw `atomic_config_write` checks omissions. R, ruamel 0.18.16 on both sides. | `v0.21.6:hermes_cli/config.py:2027–2069,2456–2497`, `v0.21.6:utils.py:447–459,529–596`, `v0.21.6:hermes_yaml.py:22–38,89–98` |
| 0.22.6–0.23.1 | File backend applies document then dotted sets/unsets using separate RT updates. First-stamp adoption; missing raw document starts with stamp, writes only on browser moves, then secures it. | `v0.22.6:hermes_cli/config_backend.py:202–208`, `v0.22.6:hermes_cli/config_version_stamp.py:78–113` |
| 0.23.2–0.23.6 | R in `utils/files.py`. File backend also clears world bits (unless exempt); full save still secures. Stop ladder on failure, retain successful prefix. | `v0.23.2:utils/files.py:518–529,600`, `v0.23.2:hermes_cli/config_backend.py:176–191,229`, `v0.23.2:hermes_cli/config.py:1251`, `v0.23.2:hermes_cli/config_migrations.py:953–1000` |
| 1.0.0 | R+ adds comment transfer, empty collection and emitter fixes and read-back guard. Ignored config bypasses migration. | `v1.0.0:hermes_yaml.py:131–196`, `v1.0.0:utils/files.py:592–717`, `v1.0.0:hermes_cli/config.py:1171–1189` |
| 1.0.1–1.0.2 | R+ with read-back guard. One ladder document, queued successful effects before final stamp/save; refuse bad rewrite. Exclusive-create path for callers requesting it. | `v1.0.1:utils/files.py:698–726,809–914`, `v1.0.1:hermes_cli/config_migrations.py:64–110,1116–1188`, `v1.0.2:hermes_cli/config.py:1125–1138,1160–1216,2138–2179` |

**When.** Update tail and startup migration, not every load. Read starting stamp once for eligibility. Missing file normally reads current; no blanket creation. A behind stamp itself requires a final write even when no value matched. Before 0.21.5 unstamped can enter older rungs; then use the unversioned subset. 0.21.4–0.23.1 catches rung failures and can still stamp latest. From 0.23.2 on failure advance only to `max(start, failed−1)` for explicit stamps; do not stamp an unstamped failure. Account for independent repairs (including 46/50 from 0.22.1) and MCP disables even without stamp advancement; do not rewrite newer documents. From 1.0.1 `commit_migration` skips equal final maps. See [stamp guards](config.md#config-stamp-advance), `v2026.8.3:hermes_cli/config_migrations.py:671`, `v2026.9.21:hermes_cli/config_migrations.py:731`, `v2026.9.24:hermes_cli/config_migrations.py:759`, `v0.22.1:hermes_cli/config_migrations.py:874`, `v0.23.2:hermes_cli/config_migrations.py:953`, `v1.0.2:hermes_cli/config_migrations.py:97`.

**Order and defaults.** Preserve the actual caller's ordered mapping. A raw reread is not a merged load. A merged load copies defaults in declaration order, recursively overrides in place, appends unknowns, ignores null over mapping. Thus P can reorder to schema order on merged input, not by alphabet; raw stamp assignment appends only if absent. Full migration save uses stripping on, merge-existing off. Remove managed overrides, canonicalize max turns then model keys, restore eligible env references against raw and last expansion, recursively drop implicit default-equal leaves and emptied default subtrees; preserve stamp and explicit raw leaf paths, not a blanket copy of `DEFAULT_CONFIG`. From 1.0.1 exclude scalar paths where the default is a dict. Iterate surviving keys in candidate order. Use the rung order and `save-N` projections in [PASSES §2](PASSES.md#2-sequences), not a single merged-default dump. `v2026.8.3:hermes_cli/config.py:2435,2673–2730,3347,3550–3594`, `v2026.9.24:hermes_cli/config.py:1374,1693,1841`, `v1.0.1:hermes_cli/config.py:1509`, `v1.0.2:hermes_cli/config.py:1322–1337,1449,1488–1525,1551,2150–2177`.

**Other passes.** Raw writes do not acquire the full-save example suffix or strip defaults. Restore protected model settings only on proven snapshot mismatch (`v1.0.2:hermes_cli/backup.py:1706–1771`). On resolved default/retired opt-out only, pop top-level alias then set nested `gateway.multiplex_profiles`, through `_write_user_config` (`v2026.9.24:hermes_cli/gateway_migrate.py:386`, `v0.21.6:hermes_cli/config.py:3549`, `v1.0.2:hermes_cli/gateway_migrate.py:420`). Desktop returning-user latch only 0.21.6–7: if history but no guide or latch, add `onboarding.seen.setup_intro: true` via raw writer (`v0.21.6:agent/onboarding.py:232–249`, `v0.21.7:hermes_cli/setup_profile.py:146`). Left-core from 0.21.6 records proven use/install in sorted unions, not plugin downloads (`v0.21.6:hermes_cli/left_core_migration.py:200–228`, `v1.0.2:hermes_cli/left_core_migration/migrate.py:211–268`). From 0.23.2 settled defaults use dotted `_default_plugins_installed` sorted union on existing files, stamped raw creation otherwise (`v0.23.2:hermes_cli/default_plugins.py:60–72`, `v1.0.2:hermes_cli/default_plugins.py:151–163`). From 0.23.6 avoid inferring Labs use on first stamp (`v0.23.6:hermes_cli/config_version_stamp.py:86–121`, `v1.0.2:hermes_cli/config_version_stamp.py:86–129`).

### `config.yaml` backup siblings and `backups/config/`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–0.21.2 | Parse warning `_backup_corrupt_config`: nonempty source, `copy2` as `config.yaml.corrupt.<local YYYYMMDD-HHMMSS>.bak` alongside, skip same-size prior corruption. | `v2026.8.3:hermes_cli/config.py:45–93,133`, `v2026.9.7:hermes_cli/config.py:52–75` |
| 0.21.2 | `backup_config` moves loose `config.yaml.bak.[0-9]*`, `config.yaml.corrupt.*.bak`, `config.yaml.bak-pre-migrate-*` regular nonlinks by replace, same name, before dedup. New backups under `backups/config/config.yaml.<reason>.<local YYYYMMDD-HHMMSS>`, `copy2`, content and mode of original. | `v2026.9.11:hermes_cli/config.py:83,491`, `v2026.9.11:hermes_cli/config_backups.py:22–80` |
| 0.21.3–0.23.1 | Successful effective load also requests `good`; not just saves. Skip absent/empty, newest same reason byte-equal, destination exists/link. Keep five per reason by reverse lexical name. | `v2026.9.14:hermes_cli/config.py:2217`, `v2026.9.14:hermes_cli/config_backups.py:35–100` |
| 0.23.2–1.0.0 | Additionally clear other bits on previous nonlinks, secure moved/new files. Backend without file tooling skips. | `v0.23.2:hermes_cli/config_backups.py:44–85,111–121`, `v0.23.2:hermes_cli/config_backend.py:176–191` |
| 1.0.1–1.0.2 | Before full save also `pre-shrink` if ≥1024 bytes and loses model/plugins/delegation or at least half the top-level keys. For good backups spare largest (name breaks tie) stale copy ≥max(1024, twice largest retained). | `v1.0.1:hermes_cli/config.py:2186`, `v1.0.2:hermes_cli/config_backups.py:21–127,153–163`, `v1.0.2:hermes_cli/config.py:2040` |

Never dump a backup. A load between two logical saves can capture neither endpoint (§4). Do not manufacture a `.bak` on every step or relocate arbitrary Docker backups. See [relocation](config.md#config-backups-relocate).

### `profiles/hermes-setup/profile.yaml`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.5 only | Desktop `ensure_setup_profile` with no existing role owner but named profile: `write_profile_meta` assigns role `setup` last if absent, preserves other loaded keys, P, no help, preserved bits. Not a clone; no SOUL write. | `v2026.9.24:hermes_cli/setup_profile.py:52–77`, `v2026.9.24:hermes_cli/profiles.py:575–581,854–892`, `v2026.9.24:utils.py:403–431` |

### `.env` (root and named homes)

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–end | `backfill_profile_envs`: direct missing profile file only, literal per tag incl. terminal LF, chmod 0600. No synthesized root file. | `v2026.8.3:hermes_cli/profiles.py:1229–1274`, `v2026.9.7:hermes_cli/profiles.py:65,939`, `v1.0.2:hermes_cli/profiles.py:108,1489–1501` |
| 0.20.0–0.21.0 | `sanitize_env_file` before version check, temp + `atomic_replace`, secure. `save_env_value` preserves mode where available. | `v2026.8.3:hermes_cli/config.py:2150–2174,3723–3787,3865–3947` |
| 0.21.1–0.21.5 | Strict stamp read before sanitizer. `_write_env_lines` shares temp/fsync/replace for sanitation (secure), set/delete (preserve). | `v2026.9.7:hermes_cli/config.py:1308–1324,2419–2471,2574–2625` |
| 0.21.6–0.23.4 | Serialize config edits under `.env.lock`. #49 filters all defining physical lines if scoped `TERMINAL_VERCEL_RUNTIME` strips to `node24`. | `v0.21.6:hermes_cli/config.py:2545–2641,2800–2819`, `v0.21.6:hermes_cli/config_migrations.py:665–683` |
| 0.23.5–end | Special whole-binding removal below. 1.0.0 ignored config bypasses config pass. 1.0.1+ successful rung effects deferred. | `v0.23.5:hermes_cli/env_loader.py:887–915`, `v1.0.0:hermes_cli/config.py:1171–1189`, `v1.0.2:hermes_cli/config_migrations.py:731–752`, `v1.0.2:hermes_cli/config.py:2466–2487` |
| 0.20.0–end | Separate surface startup `_sanitize_env_file_if_needed`: BOM/NUL repair, temp fsync + replace, no explicit old mode restoration. | `v2026.8.3:hermes_cli/env_loader.py:355–453`, `v1.0.2:hermes_cli/env_loader.py:800–867` |

1. Config sanitizer: UTF-8-sig, replacement errors, universal newline **readlines**. For each physical line remove trailing CR/LF; keep the body of blanks and stripped-`#` comments verbatim, otherwise strip both ends; add LF. No splitting of embedded assignments. Write only on unequal decoded line lists, so BOM/CRLF alone do not trigger. Startup additionally rejects UTF-32 before UTF-16 sniff, strictly decodes BOM UTF-16 and forces rewrite; on UTF-8 reject initial U+FFFD. Remove NULs before normalization. `v1.0.2:hermes_cli/config.py:2225–2259,2304–2331`, `v1.0.2:hermes_cli/env_loader.py:800–859`.
2. #13 clears nonempty `LLM_MODEL`, `OPENAI_MODEL` to `KEY=` + LF. Set replaces **first** defining line, discards export/spacing/comment, else appends after ensuring LF. Match stripped line minus optional `export ` and following whitespace: exact `KEY=` through 0.20.5, partition first `=` and compare OS-policy name from 0.20.6, strip name too from 0.21.0. Quote only for `#`, either quote or whitespace; double backslashes and escape double quotes inside double quotes; empty stays raw. Ordinary removal deletes **all** matches; both use sanitized input. `v2026.8.3:hermes_cli/config_migrations.py:146–163`, `v2026.8.3:hermes_cli/config.py:3830–3862,3912–3925`, `v2026.8.27:hermes_cli/config.py:4319–4340`, `v2026.8.31:hermes_cli/config.py:4531–4540`, `v1.0.2:hermes_cli/config.py:2334–2364,2431–2487`.
3. Multiline or quoted key: strict UTF-8, refuse lossy removal; retain BOM and nonmatching/error binding original strings. For each valid matching key keep leading whitespace only through last LF, not assignment indentation. Write once if found with `newline=""`, preserving other line ends and mode. Use the tagged binding parser, not `splitlines()` (`v1.0.2:hermes_cli/env_loader.py:886–913`). Relay is a separate edit below; #52 only reads dotenv (`v0.22.6:hermes_cli/config_migrations_browser.py:12–201`).

### `relay-plugins.toml`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.4–0.21.5 | `migrate_profile_relay_env` on enabled legacy exporters without a nonempty new pointer, after successful payload construction/validation. Direct overwrite, then edit `.env`. `tomli_w` optional and absent from lock. | `v2026.9.21:hermes_cli/relay_plugin_migrate.py:79–125,152–207` |
| 0.21.6 | Same dispatch; tomli-w now locked. Exact validator replaces layered validation. | `v0.21.6:hermes_cli/relay_plugin_migrate.py:113–120`, `v1.0.2:hermes_cli/relay_plugin_migrate.py:55–120,136–197`, `v1.0.2:hermes_cli/relay_plugin_cutover.py:9` |
| 0.21.7–end | Same writer, now explicitly turn off OpenTelemetry. Runtime import still decides. | `v0.21.7:hermes_cli/relay_plugin_migrate.py:49–81,128–143` |

Ordered `version=1`, `components=[spec.to_dict()]`, ATIF/ATOF as constructed by TO. Prefix exactly these three LF-terminated lines:

```text
# NeMo Relay plugin configuration for Hermes (selected via HERMES_NEMO_RELAY_PLUGINS_TOML in .env).
# Generated by `hermes update` from the legacy HERMES_NEMO_RELAY_ATIF_*/ATOF_* variables,
# which Relay no longer reads. Edit this file to change exporters.
```

Append `tomli_w.dumps(dict(document))` unchanged. On ImportError only: stable partition scalars before containers. Skip None, lowercase bool, numeric repr, else double-quote after escaping backslash and `"`. `key = value`, blank line before nested `[a.b]` or each `[[a.b]]` dict element; reject other array items. Join LF, strip, add LF. On sanitized env lines prefix every legacy definition with `# migrated to relay-plugins.toml: ` and rstrip its old text before LF. Append `HERMES_NEMO_RELAY_PLUGINS_TOML=<quoted path>` + LF only if **no definition** (even an empty assignment counts); preserve mode. See `v1.0.2:hermes_cli/relay_plugin_migrate.py:79–120,136–197`.

### `SOUL.md`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–0.20.6 | Home ensure `_ensure_default_soul_md`: existing exact comment scaffold after newline normalization, leading BOM removal and exterior trim → tagged `DEFAULT_SOUL_MD`. Direct text, no added LF, secure. | `v2026.8.3:hermes_cli/default_soul.py:3–76`, `v2026.8.3:hermes_cli/config.py:840–858` |
| 0.21.0–end | New literal; also recognize previous seeded persona and ASCII double-hyphen variant. No rewrite of custom persona by this test. | `v2026.8.31:hermes_cli/default_soul.py:10–105`, `v1.0.2:hermes_cli/default_soul.py:9–67`, `v1.0.2:hermes_cli/config.py:511–542` |
| 0.21.1–0.21.5 | Independent rung 41, root and roster, UTF-8 direct overwrite, existing mode. From 0.21.4 only live legal nondefault named profiles beside root. | `v2026.9.7:hermes_cli/config_migrations.py:521–542`, `v2026.9.7:tools/bot_mode_probe.py:20–30`, `v2026.9.21:tools/bot_mode_probe.py:72` |
| 0.21.6–end | Same edit, read UTF-8-sig. From 1.0.1 queued effect. | `v0.21.6:hermes_cli/config_migrations.py:537–553`, `v1.0.1:hermes_cli/config_migrations.py:607–634`, `v1.0.2:bots/roster_probe.py:33` |

For #41 require literal `## Messaging other agents`; DOTALL replace `\n*## Messaging other agents[ \t]*\n.*?(?=\n## |\Z)` by one LF, then `.strip() + '\n'`. This can touch a sibling with current stamp. Not a Markdown parser. See [rung 41](config.md#config-rung-41).

### `auth.json` and `auth.json.corrupt`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0 | `_save_auth_store`: A +LF, exclusive private `.tmp.<pid>.<uuidhex>`, flush/fsync, `atomic_replace`, directory fsync, chmod 0600. UTF-8 read. | `v2026.8.3:hermes_cli/auth.py:1172–1291` |
| 0.20.1–0.21.0 | Same output; BOM now accepted. | `v2026.8.13:hermes_cli/auth.py:1253–1320` |
| 0.21.1–0.21.2 | A +LF via `_write_private_file_atomic`, directory sync, 0600. | `v2026.9.7:hermes_cli/auth.py:705–719` |
| 0.21.3–end | `_save_private_json` → J 0600 with directory sync. **No LF**. | `v2026.9.14:hermes_cli/auth.py:698–712`, `v1.0.2:hermes_cli/auth.py:767–788` |
| All | On corrupt parse, best-effort `copy2` to fixed `.json.corrupt` preserving bytes and source mode, not a save backup. Do not overwrite credentials with empty fallback. | `v2026.8.3:hermes_cli/auth.py:1194–1198`, `v1.0.2:hermes_cli/auth.py:724–750` |

`_load_auth_store` itself projects in memory. Persist on a real save, including changed pool/seed, custom key/address, suppression mutation and welcome passes, not every query. For modern dict `providers` or `credential_pool`, setdefault providers, normalize eligible stale Nous URL; legacy `systems` rebuilds `version, providers, active_provider` (only `nous_portal` becomes `nous`). Suppression dict to list follows key order. Finally set `version=1`, then fresh `updated_at=datetime.now(UTC).isoformat()`; do not move existing slots. See `v2026.8.13:hermes_cli/auth.py:1755–1820`, `v1.0.2:hermes_cli/auth.py:752–782,1072–1113`, `v1.0.2:hermes_cli/auth_constants.py:50`, [credential variants](credentials.md#auth-normalize-envelope).

For typed pool writes only, `PooledCredential.to_dict` uses dataclass order, excluding provider and extra; omit None except six status/error fields from `last_status` through `last_error_reset_at`; append non-null extras in their order, then sanitize borrowed material. Preserve untouched raw rows where the target does. Do not sort providers. See `v1.0.2:agent/credential_pool.py:193–199,277–290,2778–2854`, `v1.0.2:hermes_cli/auth.py:1095–1112`.

| From | Ordered slots (conditional fields included) | Projection |
|---|---|---|
| 0.20.0 | `id, label, auth_type, priority, source, access_token, refresh_token, last_status, last_status_at, last_error_code, last_error_reason, last_error_message, last_error_reset_at, base_url, expires_at, expires_at_ms, last_refresh, inference_base_url, agent_key, agent_key_expires_at, request_count` | `v2026.8.3:agent/credential_pool.py:224` |
| 0.21.4 | `id, label, auth_type, priority, source, access_token, refresh_token, last_status, last_status_at, last_error_code, last_error_reason, last_error_message, last_error_reset_at, status_cleared_at, base_url, expires_at, expires_at_ms, last_refresh, inference_base_url, agent_key, agent_key_expires_at, request_count, model_cooldowns` | `v2026.9.21:agent/credential_pool.py:275` |
| 1.0.0 | `id, label, auth_type, priority, source, access_token, refresh_token, last_status, last_status_at, last_error_code, last_error_reason, last_error_message, last_error_reset_at, status_cleared_at, base_url, expires_at, expires_at_ms, last_refresh, inference_base_url, agent_key, agent_key_expires_at, request_count, model_cooldowns, model_cooldown_kinds` | `v1.0.0:agent/credential_pool.py:276` |

### `.anthropic_oauth.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.1–0.21.2 | `pool-open` fork heal only. Adopted root singleton via `_write_hermes_oauth_credentials` → `_commit_private_json` → `_atomic_write_private_json`: A, exclusive 0600 `.tmp.<pid>.<8 hex>`, flush/fsync, replace. Matched profile singleton unlinked, not rewritten. | `v2026.9.7:hermes_cli/auth_oauth_grants.py:389–415,521–529`, `v2026.9.7:agent/anthropic_credentials.py:84–110,574–585` |
| 0.21.3–end | Same projection; J 0600. Write only with adoption and root singleton row. | `v2026.9.14:agent/anthropic_credentials.py:84–95,561–572`, `v1.0.2:agent/anthropic_credentials.py:132–144,1012–1023`, `v1.0.2:hermes_cli/auth_oauth_grants.py:743–769,867–875` |

Rebuild exactly `accessToken` (access token or empty string), `refreshToken`, `expiresAt` (milliseconds); include missing latter fields as null, discard extras. Coordinate both auth stores and deletion in the same transaction. See [eligibility and winner order](credentials.md#oauth-consolidate-forks).


### `cache/oauth_heal_clean.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.1 | Process only, no disk mark. | `v2026.9.7:hermes_cli/auth_oauth_grants.py:136,485–512` |
| 0.21.2–0.21.3 | `_persist_oauth_heal_clean_mark`, J 0600. Read UTF-8. Signature `[mtime_ns,size]`. | `v2026.9.11:hermes_cli/auth_oauth_grants.py:144–220,385–392,579–616` |
| 0.21.4–0.21.5 | Signature `[mtime_ns,size,ino,ctime_ns]`. | `v2026.9.21:hermes_cli/auth_oauth_grants.py:184–213,387–394`, `v2026.9.21:utils.py:38–47` |
| 0.21.6–end | UTF-8-sig read; same J output. | `v0.21.6:hermes_cli/auth_oauth_grants.py:344–373`, `v1.0.2:hermes_cli/auth_oauth_grants.py:372–440,613–620,805–858` |

Only on clean/absent/alias determination, not dirty heal; skip cache hit. Under the active auth parent read the mark mapping (cache error or wrong shape → empty), keep string keys with list values in existing order, set provider only if different. Value is `[profile_auth_path,profile_sig,profile_singleton_sig,root_auth_path,root_sig,root_singleton_sig]`; missing stat or nonapplicable singleton → null. Use real committed identities, never temporary inode numbers.


### `shared/nous_auth.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–0.21.0 | Shared publication, sorted A, private temp and replace. Not an additional save on each auth read. | `v2026.8.3:hermes_cli/auth.py:5367` |
| 0.21.1–0.21.2 | Sorted A via private helper with `os.replace`. | `v2026.9.7:hermes_cli/auth_nous.py:354–383` |
| 0.21.3–0.22.5 | `_write_shared_nous_state`: sorted J 0600. Desktop grandfathering only 0.22.0–0.22.4: qualifying anonymous welcome history, absent claim, same identity → set `welcome_claim` at source, then publish. | `v2026.9.14:hermes_cli/auth_nous.py:400`, `v0.22.0:hermes_cli/welcome_trial.py:132`, `v0.22.0:hermes_cli/auth_nous.py:433–469` |
| 0.22.6–end | Same serializer, renewal can preserve held record with separate renewal projection. No invented renewals. | `v0.22.6:hermes_cli/auth_nous.py:515–545`, `v1.0.2:hermes_cli/auth_nous.py:653–688` |

For the welcome conversion publish `_schema:1`, token pair, token type (Bearer fallback), scope/client/portal/inference using tagged defaults (guest endpoint for anonymous), obtained/expiry, nonempty auth_method/account_tier/anon_token/user_id/org_id/connectors_token/welcome_claim and UTC ISO updated_at. No wholesale auth copy. `v0.22.0:hermes_cli/auth_nous.py:433–469`.

### `mcp-tokens/<safe>.client.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.2–0.21.0 | `get_client_info`: validate, coerce, validate again. `_write_json` private exclusive temp + `os.replace`, A, `default=str`. | `v2026.8.16:tools/mcp_oauth.py:387–415,517–550` |
| 0.21.1–0.21.2 | Coerce before validation; write only successful model. A, `default=str`. | `v2026.9.7:tools/mcp_oauth.py:238–268,295–318,344–365` |
| 0.21.3–0.23.6 | J 0600, `default=str`; UTF-8-sig read from 0.21.6. | `v2026.9.14:tools/mcp_oauth.py:258–264,392–412`, `v0.21.6:tools/mcp_oauth.py:388–401,538–555` |
| 1.0.0 | Same in storage module. | `v1.0.0:tools/mcp/auth/storage.py:217–240,373–385` |
| 1.0.1–end | Pop `hermes_configured` before validation, append only literal true back on rewritten registration. | `v1.0.1:tools/mcp/auth/storage.py:398–434`, `v1.0.2:tools/mcp/auth/storage.py:235–251,400–432` |

Only opened valid registrations with truthy secret and missing/null/empty/`none` method: set `token_endpoint_auth_method=client_secret_post`. Use SDK `model_dump(mode="json", exclude_none=True)` field order, defaults, extras and URL normalization; plain dict patch insufficient. No `.bak` for this normalization; that belongs to client removal (`v1.0.2:tools/mcp/auth/storage.py:581`).

### `mcp-tokens/<safe>.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.3–0.21.5 | `stamp_issuer` / `strip_refresh_token`, reread raw dict, `_write_json` J 0600 `default=str`. | `v2026.9.14:tools/mcp_oauth.py:355–390`, `v2026.9.14:tools/mcp_oauth_provider.py:138–180` |
| 0.21.6–0.23.6 | Same, BOM accepted. | `v0.21.6:tools/mcp_oauth.py:388–401` |
| 1.0.0–end | Storage module, same output. From 1.0.1 require applicable metadata provenance. | `v1.0.0:tools/mcp/auth/storage.py:327–356`, `v1.0.1:tools/mcp/auth/coordinator.py:127` |

On proven refresh grant and current issuer only: compare after trimming trailing slashes. If absent and still falsey add `hermes_issuer`; mismatch removes refresh_token and hermes_issuer. Equal: no save. Metadata is input, not regenerated. [Issuer predicate](credentials.md#mcp-bind-refresh-issuer).

### `mcp-tokens/<safe>.client-binding.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 1.0.1–end | `_record_configured_client_evidence_locked`, before configured-client replacement, absent binding plus existing token and old client ID: J 0600 `default=str`, `client_id, evidence` (recorded issuer else metadata issuer), only if both nonempty strings. Not the final `issuer` record. | `v1.0.1:tools/mcp/auth/storage.py:493–519`, `v1.0.2:tools/mcp/auth/storage.py:235,487–519` |

### `pairing/*.json` and `platforms/pairing/*.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–0.21.0 | `_migrate_split_pairing_dirs`, U via `_secure_write`, temp + atomic replace + chmod 0600. From 0.20.6 determine implicit active directory at call. | `v2026.8.3:gateway/pairing.py:340–396`, `v2026.8.27:gateway/pairing.py:396–406` |
| 0.21.1–0.21.2 | U via `_save_json_file` and `_secure_write`. | `v2026.9.7:gateway/pairing.py:282–318` |
| 0.21.3–end | J 0600; accept BOM from 0.21.6. | `v2026.9.14:gateway/pairing.py:280–312`, `v0.21.6:gateway/pairing.py:259–312`, `v1.0.2:gateway/pairing.py:289–313` |

At store construction only direct nonempty alternate objects: `dict(alternate)` then `.update(active)`, shallow, active values win but common keys keep alternate positions. Write active only if unequal; retain alternate. Includes approved, pending and rate-limit files, not a code refresh.

### `cron/jobs.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0 | `_save_jobs_unlocked`: A. Repair nonempty bare list or nonempty jobs recovered with JSON strict=False. | `v2026.8.3:cron/jobs.py:1013–1098` |
| 0.20.1–0.20.5 | U, both merge/retry and ordinary write paths. | `v2026.8.13:cron/jobs.py:1078–1122,1249–1372` |
| 0.20.6–0.21.5 | U, also flatten nested jobs map; from 0.21.1 `_stage_jobs_payload`. | `v2026.8.27:cron/jobs.py:1356–1436`, `v2026.9.7:cron/jobs.py:1374–1384` |
| 0.21.6–end | U, also repair junk list members or invalid nested shape even when resulting list empty. | `v0.21.6:cron/jobs.py:1356–1450`, `v1.0.2:cron/jobs.py:1386,1565–1620` |

UTF-8-sig reader. Replace with exactly `jobs, updated_at` in that order, fresh `_hermes_now().isoformat()`; drop other envelope keys. Retain list order and working row key order. Nested map → for each dict value in order overlay `id=value.get('id') or key`. Missing `jobs` alone or formatting is not a repair. Temp `.jobs_*`, fsync, `atomic_replace`, secure. Not J: no guaranteed surrogate fallback.

Also on actual due-scan repairs (repeat, ID, schedule, invalid times, pause, missing or shifted slots), Desktop legacy routine pause from 0.20.3, retained error cleanup on outcome save from 0.23.2; no unconditional normalization of idle jobs. Use [cron variants](cron.md#jobs-container), `v2026.8.3:cron/jobs.py:2173`, `v2026.8.16.2:apps/desktop/src/plugins/hermes-bots/plugin.js:5225–5291`, `v2026.8.16.2:cron/jobs.py:2196–2209`, `v0.23.2:cron/jobs.py:2522–2525`, `v1.0.2:cron/jobs.py:2148,2523,3272`.

### `cron/suggestions.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–0.21.2 | `_save_raw`, A via `.sugg_` temp + fsync/atomic replace, secure. | `v2026.8.3:cron/suggestions.py:76–106`, `v2026.9.7:cron/suggestions.py:89` |
| 0.21.3–end | J 0600; 0.21.6+ read UTF-8-sig. | `v2026.9.14:cron/suggestions.py:73–76`, `v0.21.6:cron/suggestions.py:55`, `v1.0.2:cron/suggestions.py:55–76` |

Legacy list is wrapped in memory on read; on the progressive save write `suggestions` (items in original order), then `updated_at` as for jobs. Not an initial read side effect.

### `cron/bot_chat_pending/*.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.4–0.21.5 | Queued local failure suppression, update `status` then `error` to `suppressed`, null. J 0600, directory fsync. | `v2026.9.21:cron/bot_chat_delivery.py:97–124` |
| 0.21.6–0.22.2 | Same with BOM read. | `v0.21.6:cron/bot_chat_delivery.py:39–54,97–124` |
| 0.22.1–0.23.6 | Legacy drain also marks malformed/missing target `ambiguous` with exact reason before suppression. No rewrite of other statuses. | `v0.22.1:cron/bot_chat_legacy.py:35–122` |
| 1.0.0–end | Same J; outcome settlement follows durable suppression or real transfer, not a fabricated transfer. | `v1.0.0:cron/bot_chat_legacy.py:138–162`, `v1.0.2:cron/bot_chat_legacy.py:151` |

Retain all other fields. Use [mail disposition](cron.md#cron-mail-disposition) including missing-name order, no new attempt or receipt.

### `cron/persisted_error_recoveries.jsonl`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.3–end | `_record_persisted_error_recovery` only on rearm branch: D +LF append, `job_id, name` (fallback ID), `previous_next_run_at, rearmed_at` (clock ISO). | `v2026.8.16.2:cron/jobs.py:1001–1018,3338`, `v1.0.2:cron/jobs.py:1071–1097,3070` |

### `cron/timezone_migration_catchups.jsonl`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.1–end | `_record_timezone_migration_catchup` only actual catchup branch. D +LF append, `job_id, name, expr, stored_next_run_at, normalized_next_run_at, fired_at`, ISO datetimes. Do not simulate dispatch. | `v2026.9.7:cron/jobs.py:1070–1085`, `v1.0.2:cron/jobs.py:1071–1081,1172–1187,3110` |

### `sessions/sessions.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–0.21.0 | `_save_sessions_json`: A, `.sessions_` temp, fsync, atomic replace. | `v2026.8.3:gateway/session.py:1544–1582` |
| 0.21.1–0.21.2 | Same in persistence module. | `v2026.9.7:gateway/session_persistence.py:28,467–482` |
| 0.21.3–end | J 0600. BOM read from 0.21.6. From 1.0.1 cold snapshot then combined healed save. | `v2026.9.14:gateway/session_persistence.py:474–482`, `v0.21.6:gateway/session_persistence.py:265–315`, `v1.0.1:gateway/session_persistence.py:393–495`, `v1.0.2:gateway/session_persistence.py:1071–1099,1147–1149` |
| 0.22.3–end | Separate `strip_retired_mirror_routes`: when DB succeeds and normal mirroring disabled, filter actual fenced entries, J 0600 only if smaller, no header synthesis. | `v0.22.3:gateway/session_persistence.py:43–88`, `v1.0.2:gateway/session_persistence.py:173–196` |

Gateway hydration is not itself a JSON dump. DB-first merge, missing routes and eligible healing per [route-load](gateway.md#routing-import-mirror). Full snapshot writes when mirroring enabled or DB save unavailable. Prepend `_README` with exact concatenated literal (`v2026.8.3:gateway/session.py:1556–1565`, `v1.0.2:gateway/session_persistence.py:37–43`), then snapshot entries in iteration order. Disabled strip retains unrelated raw entries, underscores and malformed rows. Do not copy DB JSON spacing into this file. For typed rows use `SessionEntry.from_dict` then `to_dict`, including ISO times, optional sanitized model override/prompt pin, transport profile and nested origin when present. Retain held rows rather than projecting them as valid entries (`v0.23.5:gateway/session_persistence.py:405–480`).

| From | Ordered slots (conditional fields included) | Projection |
|---|---|---|
| 0.20.0 | `session_key, session_id, created_at, updated_at, display_name, platform, chat_type, metadata, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, total_tokens, last_prompt_tokens, estimated_cost_usd, cost_status, expiry_finalized, suspended, resume_pending, resume_reason, last_resume_marked_at, is_fresh_reset, was_auto_reset, auto_reset_reason, reset_had_activity, prev_session_id, model_override, origin` | `v2026.8.3:gateway/session.py:864` |
| 0.20.1 | `session_key, session_id, created_at, updated_at, display_name, platform, chat_type, metadata, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, total_tokens, last_prompt_tokens, estimated_cost_usd, cost_status, expiry_finalized, suspended, resume_pending, resume_reason, last_resume_marked_at, active_turn_token, active_turn_started_at, is_fresh_reset, was_auto_reset, auto_reset_reason, reset_had_activity, prev_session_id, model_override, origin` | `v2026.8.13:gateway/session.py:874` |
| 0.21.4 | `session_key, session_id, created_at, updated_at, display_name, platform, chat_type, metadata, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, total_tokens, last_prompt_tokens, estimated_cost_usd, cost_status, expiry_finalized, suspended, resume_pending, resume_reason, last_resume_marked_at, active_turn_token, active_turn_started_at, is_fresh_reset, was_auto_reset, auto_reset_reason, reset_had_activity, prev_session_id, model_override, transport_profile, origin` | `v2026.9.21:gateway/session.py:540` |
| 0.21.6 | `session_key, session_id, created_at, updated_at, display_name, platform, chat_type, metadata, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, total_tokens, last_prompt_tokens, estimated_cost_usd, cost_status, expiry_finalized, suspended, resume_pending, resume_reason, yolo, last_resume_marked_at, active_turn_token, active_turn_started_at, is_fresh_reset, was_auto_reset, auto_reset_reason, reset_had_activity, prev_session_id, model_override, prompt_pin, transport_profile, origin` | `v0.21.6:gateway/session.py:556` |
| 0.22.1 | `session_key, session_id, created_at, updated_at, display_name, platform, chat_type, metadata, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, total_tokens, last_prompt_tokens, estimated_cost_usd, cost_status, expiry_finalized, suspended, resume_pending, resume_reason, yolo, yolo_toggle, last_resume_marked_at, active_turn_token, active_turn_started_at, is_fresh_reset, was_auto_reset, auto_reset_reason, reset_had_activity, prev_session_id, model_override, prompt_pin, transport_profile, origin` | `v0.22.1:gateway/session.py:560` |

### `gateway_state.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–end | `_maybe_migrate_legacy_gateway_run_state`: root missing only, proven legacy supervised run. Direct D +LF, `gateway_state="running", desired_state="running", timestamp=int(time.time()), migrated_from="legacy-container-cmd"`. | `v2026.8.3:hermes_cli/container_boot.py:214–249`, `v1.0.2:hermes_cli/container_boot.py:175–199` |
| 0.23.6–end | `_persist_legacy_run_intent`: proven selected s6 slot with existing running/degraded/draining state, missing/null intent. Preserve mapping positions, set desired_state running. J overridden `indent=None, separators=(',', ':')`, no LF, preserve mode. | `v0.23.6:hermes_cli/container_boot.py:314–348`, `v1.0.2:hermes_cli/container_boot.py:328–348` |

### `.multiplex_opt_out_rewritten`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.5–end | Update summary consumes preexisting root marker by unlink. Gateway `persist_resolved_default` after successful retired false rewrite only: direct `RETIRED_OPT_OUT_REASON + '\n'` (concatenate three literals, no box). Not for implicit true or blocker. | `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:43–46,171–218`, `v1.0.2:hermes_cli/gateway_multiplex_mode.py:48–55,216–243` |

### `plugins/.install-metadata.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.6–0.23.4 | Eligible direct home plugin, truthy flat catalog_name and no nested catalog mapping: `_update_install_record` → `_write_install_metadata`, sorted A +LF via `atomic_write_text`, temp bits. | `v0.21.6:hermes_cli/plugins_cmd_catalog.py:91–117,142–175`, `v0.21.6:hermes_cli/plugins_cmd_git.py:37–90` |
| 0.23.5–end | Canonicalized parent match also eligible. Same dump. | `v0.23.5:hermes_cli/plugins_cmd_catalog.py:91–105`, `v1.0.2:hermes_cli/plugins_cmd_git.py:38–91` |

Remove flat catalog_name/catalog_tier; nested name, repo (source before #), tier (community fallback), pin and sha (lowercase revision) sort along with every other mapping. No `.hermes-catalog.json` write. [Receipt conversion](home-layout.md#plugins-nest-catalog-record).

### `cache/left-core-notices.jsonl`

Hermes can create or append this file on a first-stamp relative profile pin, on boot maintenance forwarding migration notices (including `backend: off`) or, from 0.23.2, a failed-rung warning, and during left-core startup recovery without a terminal sink. The offline tool models the update tail, reports its results directly, and never creates, appends or consumes the file; existing bytes and metadata stay untouched. `v0.22.6:hermes_cli/config_migrations_browser.py:134–146,168–177,198`; `v0.22.6` and `v0.23.1:hermes_cli/post_update.py:109–112`; `v0.23.2` and `v1.0.0` same path `:117–130`; `v1.0.1` and `v1.0.2` same path `:118–131`; `v0.22.6:hermes_cli/left_core_migration.py:1113–1136`; `v1.0.2:hermes_cli/left_core_migration/migrate.py:620–645`.

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.22.6–0.23.5 | `_queue_notice`: D of **message string** +LF, append only if exact encoded line absent in UTF-8-sig splitlines, under lock. | `v0.22.6:hermes_cli/left_core_migration.py:732–764` |
| 0.23.6–end | Same. Claim reads and unlinks whole file, not rewrite. From 1.0.1 first-stamp notices can be pinned until successful creation. | `v0.23.6:hermes_cli/left_core_migration/notices.py:24–56`, `v1.0.1:hermes_cli/config_version_stamp.py:86–129`, `v1.0.2:hermes_cli/config_migrations_browser.py:134–151`, `v1.0.2:hermes_cli/left_core_migration/notices.py:42–77` |

### Left-core and default-plugin markers

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.21.6 | Failure backoff `cache/left-core-<plugin>.failed`: touch, not a JSON receipt. Do not create on local adoption. | `v0.21.6:hermes_cli/left_core_migration.py:236–248` |
| 0.23.6–end | `_say_once` writes `cache/left-core.said-<plugin>` only for changed outcome. Direct UTF-8 outcome without LF, compare UTF-8-sig. | `v0.23.6:hermes_cli/left_core_migration/migrate.py:324–340`, `v1.0.2:hermes_cli/left_core_migration/migrate.py:316,349–367` |
| Installer only | `cache/default-plugins.placed-*`, `.installing-*` and `left-core.placed-*`, `.installing-*` are process/installation evidence, not outputs of recording existing installs. No new `default-plugins.settled` for unperformed fetch. | `v0.23.2:hermes_cli/default_plugins.py:185`, `v0.23.5:hermes_cli/left_core_migration.py:1028,1355`, `v1.0.2:hermes_cli/left_core_migration/homes.py:183–197`, `v1.0.2:hermes_cli/default_plugins.py:237–249,627–638` |

See [settled defaults](home-layout.md#plugins-record-settled-defaults). Actual installer success cache in 1.0.2 uses D via atomic text, `identity, defaults_hash`, optionally sorted defaults and live_cache_sig. Do not synthesize success, started PID or failure timestamps.

### `skills/.bundled_manifest`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–0.20.4 | `_write_manifest` temp `.bundled_manifest_`, fsync/atomic replace, `"\n".join(sorted records)+"\n"` (empty → LF). | `v2026.8.3:tools/skills_sync.py:113–188` |
| 0.20.5–0.21.0 | Same bytes, `atomic_write_text(preserve_mode=True)`. | `v2026.8.19:tools/skills_sync.py:211–220` |
| 0.21.1–end | Concatenate each sorted `name:hash\n`; empty → zero bytes. Preserve mode. From 0.21.6 also spare active and archived names. | `v2026.9.7:tools/skills_sync.py:112–132`, `v0.21.6:tools/skills_sync.py:113–165`, `v1.0.2:tools/skills_sync.py:116–168` |

On bundled sync with complete target inventory and no opt-out, strip nonblank lines, split on first colon, trim both, bare name gets empty hash, last duplicate wins. Remove obsolete names only; rewrite for actual cleanup, not on read. [Provenance guards](home-layout.md#skills-clean-bundled-provenance).

### `skills/.sync_state`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–0.21.0 | `read_sync_state` → `write_sync_state`, sorted U, temp + fsync/`os.replace`. | `v2026.8.3:tools/skills_sync_client.py:954–1010` |
| 0.21.1–0.21.5 | Same sorted U via `atomic_write_text`, `.sync_state_`, creation mode per §2. No import later. | `v2026.9.7:tools/skills_sync_client.py:259–290`, `v2026.9.24:tools/skills_sync_client.py:259–290` |

Only absent destination and old `.sync_manifest` JSON object: overlay on `head:null, skills:{}`; retain extras. Old file removed best effort after write; verify destination before removal in tool. [Retirement](home-layout.md#skills-import-sync-state).

### `checkpoints/store/info/exclude`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.23.0–0.23.2 | `_write_default_excludes` on initialized store with HEAD: compare UTF-8-sig universal text, direct overwrite only if missing/different, `"\n".join(DEFAULT_EXCLUDES)+"\n"`. | `v0.23.0:tools/checkpoint_manager.py:98,662–673` |
| 0.23.3–end | Same literal order; do not merge user patterns. BOM/CRLF alone survive equality. | `v0.23.3:agent/checkpoints/manager.py:95,651`, `v1.0.2:agent/checkpoints/manager.py:651–661` |

### `plugin-data/hermes-achievements/scan_snapshot.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.4–0.21.5 | Dashboard `_data_file` on first access if destination missing: read same basename under `plugins/hermes-achievements/` as UTF-8, direct write text, preserve BOM as character. | `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–184`, `v2026.9.7:plugins/hermes-achievements/dashboard/plugin_api.py:158–164` |
| 0.21.6–end | Source UTF-8-sig removes BOM. Same universal newlines, preserve presence/absence of terminal newline and old file. Not `_write_json`; even invalid JSON can move as text. | `v0.21.6:plugins/hermes-achievements/dashboard/plugin_api.py:161–170`, `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161–187` |

### `plugin-data/hermes-achievements/scan_checkpoint.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.4–0.21.5 | Dashboard `_data_file` on first access if destination missing: read same basename under `plugins/hermes-achievements/` as UTF-8, direct write text, preserve BOM as character. | `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–184`, `v2026.9.7:plugins/hermes-achievements/dashboard/plugin_api.py:158–164` |
| 0.21.6–end | Source UTF-8-sig removes BOM. Same universal newlines, preserve presence/absence of terminal newline and old file. Not `_write_json`; even invalid JSON can move as text. | `v0.21.6:plugins/hermes-achievements/dashboard/plugin_api.py:161–170`, `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161–187` |

### `plugin-data/hermes-achievements/state.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.4–0.21.5 | Dashboard `_data_file` on first access if destination missing: read same basename under `plugins/hermes-achievements/` as UTF-8, direct write text, preserve BOM as character. | `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–184`, `v2026.9.7:plugins/hermes-achievements/dashboard/plugin_api.py:158–164` |
| 0.21.6–end | Source UTF-8-sig removes BOM. Same universal newlines, preserve presence/absence of terminal newline and old file. Not `_write_json`; even invalid JSON can move as text. | `v0.21.6:plugins/hermes-achievements/dashboard/plugin_api.py:161–170`, `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161–187` |

### `cache/schema_columns.json`

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.1–0.21.0 | `_parse_schema_columns` during state open, D via `.schema_columns.` temp + `os.replace` on cache miss. | `v2026.8.13:hermes_state_schema.py:443–531`, `v2026.8.13:hermes_state_common.py:249` |
| 0.21.1–0.23.2 | Same output; do not sort table names. | `v2026.9.7:hermes_state_schema.py:593–638`, `v2026.9.7:hermes_state_common.py:269` |
| 0.23.3–end | Same in persistence package. | `v0.23.3:persistence/sqlite/_schema.py:795–838`, `v0.23.3:persistence/sqlite/_schema_ddl.py:116`, `v1.0.2:persistence/sqlite/_schema.py:796–840` |

Use SHA-256 hex of exact UTF-8 `SCHEMA_SQL` including whitespace. Valid matching hash + tables dict of column maps of string values short-circuits. Else execute target DDL in scratch in-memory SQLite, enumerate non-`sqlite_%` tables in sqlite_master result order, PRAGMA table_info order, join nonempty type, NOT NULL if notnull and not pk, DEFAULT plus verbatim non-null default with spaces. Emit `schema_hash, tables`. This is a regenerable cache, not a user-schema marker. `v1.0.2:persistence/sqlite/_schema_ddl.py:179`, `v1.0.2:persistence/sqlite/_state/keys.py:14`, `v1.0.2:persistence/sqlite/_schema.py:802–839`.

### Updater pre-update snapshots — writer inventory, ownership pending

This is the installed updater’s **before-code-swap** backup, not a feature/store initializer, the `config-backups` history, or the upgrade engine’s kept preimage. The tagged protected-model helper reads an attributable same-run image; the offline `protected-model` instead reads the same home’s release-pair-start config preimage, with no updater snapshot read or write. The configuration catalogue classifies generic quick-snapshot retention/explicit/failure recovery separately; no pass owns creation of the updater snapshot, nor is there an explicit creation exclusion. See the pending decision below.

**What is captured.** The same quick allowlist at the six audited targets: `state.db`, `config.yaml`, `.env`, `auth.json`, `cron/jobs.json`, `cron/executions.db`, `gateway_state.json`, `channel_directory.json`, `channel_aliases.json`, `processes.json`, `gateway/discord_message_recovery.db`, `projects.db`, `response_store.db`, `memory_store.db`, `verification_evidence.db`, `kanban.db`, `kanban/boards`, `pairing`, `platforms/pairing`, `feishu_comment_pairing.json`. Missing inputs are skipped. The three directory entries are walked recursively for files, skipping `workspaces` and `attachments` subtrees; non-`.db` files in those walks take the ordinary copy path (not the SQLite backup API). The quick path is **not** a census of every existing SQLite store. It uses a 1 GiB per-file cap on this path and tracks failed/skipped DBs in `manifest.json`. A selected ordinary `.db` uses a read-only SQLite source and the backup API to include committed WAL state, not the ledger’s own schema open; on some SQLite runtimes a WAL-mode source read can leave a source `-shm`. The final tag routes `state.db`/`shared-state.db` names through store admin instead. `v2026.8.13:hermes_cli/backup.py:1101–1133,1228–1290,1336–1358`; `v1.0.2:hermes_cli/backup.py:360–366,1223–1252,1279–1285,1331–1354`, `backup_restore.py:49–56`, `backup_sqlite.py:181–205`.

**Mode and retention.** `--no-backup` wins over `--backup` (full); otherwise `updates.pre_update_backup`, case/space normalized, defaults to `quick` (also fallback for unrecognized values or config-load failure). `false/off/none/disabled` skips both; `true/full/zip` runs quick **plus** full ZIP. Quick writes each selected home’s `state-snapshots/YYYYMMDD-HHMMSS-pre-update[-N]/` (UTC, collision suffix starting at 2; `manifest.json` plus files at relative paths). The updater passes **keep 1**, not the generic quick default of 20. After a successful complete publication, reverse-name sort of all non-hidden, non-`.partial` directories in that home (not limited to the `pre-update` label) retains the first; failed or size-skipped DBs suppress pruning, and failed deletions can leave more than one. `v2026.8.13:hermes_cli/update_cmd.py:2596–2647,2650–2664,2694–2698`, `backup.py:1207–1215,1348–1358,1599–1622`; `v1.0.2:hermes_cli/update_cmd_maint.py:32,807–837,868–885,948–968`, `backup.py:1199–1212,1342–1354,1859–1882`.

Full ZIP uses the default installation-root walk (including profile data where included by the walk), not the quick allowlist or its size cap. It excludes the tagged regenerable trees, prior backups and SQLite sidecars; the later walk also excludes `state-snapshots`, browser/runtime trees and most cache data (keeps designated artifact subtrees). Selected `.db` members go through the SQLite snapshot path. Output is `<root>/backups/pre-update-YYYY-MM-DD-HHMMSS.zip` (local time). `updates.backup_keep` defaults to **5**, clamped to at least 1; complete archives with the prefix are pruned by reverse filename, not manual nonmatching ZIPs. From 0.21.6 incomplete salvage ZIPs are excluded from that count and the failure path retains at most the newest such salvage, without rotating complete archives. `v2026.8.13:hermes_cli/update_cmd.py:2766–2774`, `backup.py:55–82,1660–1686,1700–1717,1783–1802,1819–1837`; `v0.21.6:hermes_cli/backup.py:1125–1172`; `v1.0.2:hermes_cli/update_cmd_maint.py:909–916,983–988`, `backup.py:88–122,311–355,401–427,1055–1116,1960–1975`.

| Target | Invocation and scope | Quick allowlist / publication / retention evidence | Older recovery use |
|---|---|---|---|
| 0.20.1 | `v2026.8.13:hermes_cli/update_cmd.py:3923,2596–2647,2694–2698`; invoking home only. | `backup.py:1101–1133,1207–1215,1289,1336–1358,1599–1622`; source `342–355`. | Source-update guard uses current ID (`update_cmd.py:4619–4634`); distinct ZIP-update branch searches previous verified state images (`:1055–1088`). |
| 0.21.2 | `v2026.9.11:hermes_cli/update_cmd.py:1289`, `update_cmd_maint.py:43,694–718,745–762,825`; invoking plus eligible siblings (introduced 0.20.6, `v2026.8.27:hermes_cli/update_cmd.py:4393–4402`). | `backup.py:1067–1085,1173–1176,1195–1207,1221–1231`; source `296–305`. | Newest valid `state.db` in home’s snapshots, not tied to this run’s ID (`update_cmd_maint.py:500–531`). |
| 0.22.1 | `v0.22.1:hermes_cli/update_cmd.py:1839`, `update_cmd_maint.py:30,609–632,660–677,740`; invoking plus siblings. | `backup.py:1104–1122,1298–1304,1383,1455–1465,2048–2071`; `backup_sqlite.py:31–55`. | Same fallback, also via sibling sweep (`update_cmd_maint.py:433–476`). |
| 0.23.2 | `v0.23.2:hermes_cli/update_cmd.py:1818`, `update_cmd_maint.py:30,625–647,676–693,756`; invoking plus siblings. | `backup.py:1087–1105,1284–1288,1368,1440–1450,1955–1978`; `backup_sqlite.py:142–169`. | Same fallback (`update_cmd_maint.py:437–467`), still carried at 0.23.5 (`v0.23.5` same path `:435–470`). |
| 0.23.6 | `v0.23.6:hermes_cli/update_cmd.py:1818`, `update_cmd_maint.py:32,814–837,868–885,948`; invoking plus siblings. | `backup.py:985–1003,1182–1186,1266,1329–1336,1841–1864`; `backup_sqlite.py:158–185`. | Guard switches to this update’s snapshot ID only (`update_cmd_maint.py:620–651`). |
| 1.0.2 | `v1.0.2:hermes_cli/update_cmd.py:1844`, `update_cmd_maint.py:32,814–837,868–885,948–968`; eligible siblings from `backup.py:1613–1675`. | `backup.py:1003–1026,1199–1212,1223–1226,1279–1285,1331–1354,1859–1882`; `backup_sqlite.py:181–205`. | Same-run ID for invoking and sibling state guards (`update_cmd_maint.py:620–673`); no arbitrary older image as fallback there. |

**Readers after a jump.** Yes, an earlier update’s snapshot can be read by a later updater: the historical corruption fallback above searches by filename and validates the copy, without requiring the ID for this update (e.g. if backup was disabled, failed, or omitted the bad store). The selected file need not have been written by an updater. The tagged cron lost-jobs guard is separate and compares/restores from the supplied **same-run** ID, not arbitrary history (`v2026.8.13:hermes_cli/update_cmd.py:4931–4944`; `v1.0.2:hermes_cli/backup.py:1569–1595,1830–1849`), like the protected-model attribution but for a different file/predicate. At 1.0.2 explicit list/restore still sees retained older quick snapshots (`backup.py:1381–1404,1422–1440,1505–1520`); no ordinary idle feature boot was identified that requires a previous updater snapshot.

**PENDING DECISION — proposal only.** (i) Do not create or prune updater snapshots: the engine’s kept preimage is the safety copy, and an incidental read-only WAL-index `-shm` is not payload data. After 32 successful default pairs this leaves the home’s preexisting backup directory contents untouched and adds no recognizable updater recovery point, whereas a real default chain usually leaves one latest complete quick image per eligible home. A historical corruption fallback or explicit list/restore could see only preexisting images, never the engine’s preimage as if it were the tagged snapshot; same-run readers still require an attributable source. (ii) Reproduce one eligible pre-pair snapshot per home as a real update would, with the tagged mode, scope and retention (and full ZIP only when selected), using private SQLite reads. Under 32 successful complete default pairs, creation occurs 32 times for a home eligible throughout but **one**, not 32, normally survives (incomplete/disabled runs or prune faults can leave a different set). On a full-mode chain the ZIP count follows `backup_keep`, not the quick cap. Later eligible recovery/list/restore sees the corresponding per-pair images/IDs, with the same attribution and historical fallback limits; a new 1.0.2 update still does not select an arbitrary older snapshot for its guarded state restore. Neither option assigns a pass or authorizes a new write yet.

### Transfers, permissions and negative inventory

| Release / operation | Trigger and output | Source |
|---|---|---|
| 0.20.0–end | On absent checkpoint store, move eligible direct children as-is under `checkpoints/legacy-<local YYYYMMDD-HHMMSS>/`; skip store, `.last_prune`, `legacy-*`. Routed base from 0.21.3. | `v2026.8.3:tools/checkpoint_manager.py:373–438`, `v2026.9.14:tools/checkpoint_manager.py:387–401`, `v1.0.2:agent/checkpoints/manager.py:535–606` |
| 0.21.2–end | Desktop discovery renames noncolliding profile `desktop-plugins/<id>/` directories intact into root, not JSON resaves. Exclude launched profiles from 0.23.4. | `v2026.9.11:apps/desktop/electron/desktop-plugins-root.ts:81–136`, `v0.23.4:apps/desktop/electron/desktop-plugins-root.ts:161–216` |
| 0.21.6–end | Enabled local runtime renames direct noncolliding model/asset GGUF files unchanged, not sidecars. | `v0.21.6:hermes_cli/local_runtime/bootstrap.py:92–133` |
| 0.20.0–end | Iron Proxy writable state-directory access chmod 0700 only, no mappings rewrite. Offline mode/creation only when a modeled START reaches that helper. | `v2026.8.3:agent/proxy_sources/iron_proxy.py:365`, `v1.0.2:agent/proxy_sources/iron_proxy.py:149` |
| 0.21.2–end | Existing `vault/vault.key` chmod 0600 only after read, from 0.22.6 before read. Offline mode repair only at a modeled START reaching this reader. | `v2026.9.11:agent/vault_store.py:240–259`, `v0.22.6:agent/vault_store.py:273–287` |

The inventory uses [PASSES §1](PASSES.md#1-pass-list), not every name in the area inventories. SQLite rows (including JSON columns), SQLite sidecars, temporary locks, live services, installer runs and notifications are not stand-alone conversion serializers. No rewrite inferred for legacy `gateway.json`, desktop preferences, standalone token caches, MCP metadata, session transcripts, board descriptors, memory notes, SKILL.md, cron output Markdown or old snapshot manifests. See [gateway](gateway.md#routing-import-mirror), [home layout](home-layout.md#desktop-lift-profile-plugins), [credentials](credentials.md#pool-reconcile-seeds), [cron](cron.md#jobs-container), [kanban](kanban.md), [other stores](other-stores.md), [schema](state-schema.md), [FTS](state-fts.md) and [backfills](state-backfills.md).

## 3. Serializer versions by release

Each cell gives the exact lock version and **line of the package name** in that row's `tag:uv.lock` (version immediately follows); — means no such package record. Stamp links are to literal defaults, not inferred from version order. Locks describe the build, not what an arbitrary installation actually imported. In particular a PyYAML record after the reader switch is not evidence that config still uses it. `toml` is not the selected Relay writer. MCP and Pydantic govern projection before JSON encoding.

| TO | Tag and lock | PyYAML | ruamel.yaml | clib | toml | tomli-w | python-dotenv | mcp | pydantic | Stamp and source |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.20.0 | `v2026.8.3:uv.lock` | 6.0.3 :3658 | 0.18.17 :3873 | 0.2.15 :3885 | 0.10.2 :4406 | — | 1.2.2 :3560 | 1.28.1 :2388 | 2.13.4 :3354 | 33 `v2026.8.3:hermes_cli/config_defaults.py:3125` |
| 0.20.1 | `v2026.8.13:uv.lock` | 6.0.3 :3653 | 0.18.17 :3868 | 0.2.15 :3880 | 0.10.2 :4392 | — | 1.2.2 :3555 | 1.28.1 :2383 | 2.13.4 :3349 | 34 `v2026.8.13:hermes_cli/config_defaults.py:3350` |
| 0.20.2 | `v2026.8.16:uv.lock` | 6.0.3 :3659 | 0.18.17 :3874 | 0.2.15 :3886 | 0.10.2 :4398 | — | 1.2.2 :3561 | 1.28.1 :2389 | 2.13.4 :3355 | 37 `v2026.8.16:hermes_cli/config_defaults.py:3476` |
| 0.20.3 | `v2026.8.16.2:uv.lock` | 6.0.3 :3710 | 0.18.17 :3925 | 0.2.15 :3937 | 0.10.2 :4449 | — | 1.2.2 :3612 | 2.0.0 :2427 | 2.13.4 :3406 | 37 `v2026.8.16.2:hermes_cli/config_defaults.py:3533` |
| 0.20.4 | `v2026.8.18:uv.lock` | 6.0.3 :3710 | 0.18.17 :3925 | 0.2.15 :3937 | 0.10.2 :4449 | — | 1.2.2 :3612 | 2.0.0 :2427 | 2.13.4 :3406 | 37 `v2026.8.18:hermes_cli/config_defaults.py:3560` |
| 0.20.5 | `v2026.8.19:uv.lock` | 6.0.3 :3710 | 0.18.17 :3925 | 0.2.15 :3937 | 0.10.2 :4449 | — | 1.2.2 :3612 | 2.0.0 :2427 | 2.13.4 :3406 | 38 `v2026.8.19:hermes_cli/config_defaults.py:3630` |
| 0.20.6 | `v2026.8.27:uv.lock` | 6.0.3 :3712 | 0.18.17 :3927 | 0.2.15 :3939 | 0.10.2 :4460 | — | 1.2.2 :3614 | 2.0.0 :2429 | 2.13.4 :3408 | 39 `v2026.8.27:hermes_cli/config_defaults.py:3847` |
| 0.21.0 | `v2026.8.31:uv.lock` | 6.0.3 :3815 | 0.18.17 :4030 | 0.2.15 :4042 | 0.10.2 :4563 | — | 1.2.2 :3717 | 2.0.0 :2532 | 2.13.4 :3511 | 39 `v2026.8.31:hermes_cli/config_defaults.py:3964` |
| 0.21.1 | `v2026.9.7:uv.lock` | 6.0.3 :3815 | 0.18.17 :4030 | 0.2.15 :4042 | 0.10.2 :4563 | — | 1.2.2 :3717 | 2.0.0 :2532 | 2.13.4 :3511 | 41 `v2026.9.7:hermes_cli/config_defaults.py:2342` |
| 0.21.2 | `v2026.9.11:uv.lock` | 6.0.3 :3815 | 0.18.17 :4030 | 0.2.15 :4042 | 0.10.2 :4563 | — | 1.2.2 :3717 | 2.0.0 :2532 | 2.13.4 :3511 | 42 `v2026.9.11:hermes_cli/config_defaults.py:2371` |
| 0.21.3 | `v2026.9.14:uv.lock` | 6.0.3 :3932 | 0.18.17 :4147 | 0.2.15 :4159 | 0.10.2 :4680 | — | 1.2.2 :3834 | 2.0.0 :2609 | 2.13.4 :3628 | 44 `v2026.9.14:hermes_cli/config_defaults.py:2418` |
| 0.21.4 | `v2026.9.21:uv.lock` | 6.0.3 :3943 | 0.18.17 :4158 | 0.2.15 :4170 | 0.10.2 :4691 | — | 1.2.2 :3845 | 2.0.0 :2620 | 2.13.4 :3639 | 45 `v2026.9.21:hermes_cli/config_defaults.py:2606` |
| 0.21.5 | `v2026.9.24:uv.lock` | 6.0.3 :3921 | 0.18.17 :4136 | 0.2.15 :4148 | 0.10.2 :4669 | — | 1.2.2 :3823 | 2.0.0 :2598 | 2.13.4 :3617 | 46 `v2026.9.24:hermes_cli/config_defaults.py:2652` |
| 0.21.6 | `v0.21.6:uv.lock` | 6.0.3 :5478 | 0.18.16 :5881 | — | 0.10.2 :6508 | 1.2.0 :6517 | 1.2.2 :5368 | 2.0.0 :3506 | 2.13.4 :5085 | 50 `v0.21.6:hermes_cli/config_defaults.py:2721` |
| 0.21.7 | `v0.21.7:uv.lock` | 6.0.3 :5478 | 0.18.16 :5881 | — | 0.10.2 :6508 | 1.2.0 :6517 | 1.2.2 :5368 | 2.0.0 :3506 | 2.13.4 :5085 | 50 `v0.21.7:hermes_cli/config_defaults.py:2721` |
| 0.22.0 | `v0.22.0:uv.lock` | 6.0.3 :5344 | 0.18.16 :5747 | — | 0.10.2 :6374 | 1.2.0 :6383 | 1.2.2 :5234 | 2.0.0 :3372 | 2.13.4 :4951 | 50 `v0.22.0:hermes_cli/config_defaults.py:2721` |
| 0.22.2 | `v0.22.2:uv.lock` | 6.0.3 :5354 | 0.18.16 :5757 | — | 0.10.2 :6384 | 1.2.0 :6393 | 1.2.2 :5244 | 2.0.0 :3382 | 2.13.4 :4961 | 50 `v0.22.2:hermes_cli/config_defaults.py:2721` |
| 0.22.1 | `v0.22.1:uv.lock` | 6.0.3 :5354 | 0.18.16 :5757 | — | 0.10.2 :6384 | 1.2.0 :6393 | 1.2.2 :5244 | 2.0.0 :3382 | 2.13.4 :4961 | 51 `v0.22.1:hermes_cli/config_defaults.py:2721` |
| 0.22.3 | `v0.22.3:uv.lock` | 6.0.3 :5354 | 0.18.16 :5757 | 0.2.15 :5766 | 0.10.2 :6432 | 1.2.0 :6441 | 1.2.2 :5244 | 2.3.0 :3384 | 2.13.4 :4961 | 51 `v0.22.3:hermes_cli/config_defaults.py:2732` |
| 0.22.4 | `v0.22.4:uv.lock` | 6.0.3 :5354 | 0.18.16 :5757 | 0.2.15 :5766 | 0.10.2 :6432 | 1.2.0 :6441 | 1.2.2 :5244 | 2.3.0 :3384 | 2.13.4 :4961 | 51 `v0.22.4:hermes_cli/config_defaults.py:2732` |
| 0.22.5 | `v0.22.5:uv.lock` | 6.0.3 :5383 | 0.18.16 :5786 | 0.2.15 :5795 | 0.10.2 :6461 | 1.2.0 :6470 | 1.2.2 :5273 | 2.3.0 :3378 | 2.13.4 :4990 | 51 `v0.22.5:hermes_cli/config_defaults.py:2731` |
| 0.22.6 | `v0.22.6:uv.lock` | 6.0.3 :5661 | 0.18.16 :6089 | 0.2.15 :6098 | 0.10.2 :6805 | 1.2.0 :6814 | 1.2.4 :5504 | 2.3.0 :3552 | 2.14.1 :5167 | 52 `v0.22.6:hermes_cli/config_defaults.py:2711` |
| 0.22.7 | `v0.22.7:uv.lock` | 6.0.3 :5661 | 0.18.16 :6089 | 0.2.15 :6098 | 0.10.2 :6805 | 1.2.0 :6814 | 1.2.4 :5504 | 2.3.0 :3552 | 2.14.1 :5167 | 52 `v0.22.7:hermes_cli/config_defaults.py:2711` |
| 0.23.0 | `v0.23.0:uv.lock` | 6.0.3 :5661 | 0.18.16 :6089 | 0.2.15 :6098 | 0.10.2 :6805 | 1.2.0 :6814 | 1.2.4 :5504 | 2.3.0 :3552 | 2.14.1 :5167 | 52 `v0.23.0:hermes_cli/config_defaults.py:2709` |
| 0.23.1 | `v0.23.1:uv.lock` | 6.0.3 :5663 | 0.18.16 :6091 | 0.2.15 :6100 | 0.10.2 :6798 | 1.2.0 :6807 | 1.2.4 :5506 | 2.3.0 :3554 | 2.14.1 :5169 | 53 `v0.23.1:hermes_cli/config_defaults.py:2700` |
| 0.23.2 | `v0.23.2:uv.lock` | 6.0.3 :5663 | 0.18.16 :6091 | 0.2.15 :6100 | 0.10.2 :6798 | 1.2.0 :6807 | 1.2.4 :5506 | 2.3.0 :3554 | 2.14.1 :5169 | 53 `v0.23.2:hermes_cli/config_defaults.py:2666` |
| 0.23.3 | `v0.23.3:uv.lock` | 6.0.3 :5663 | 0.18.16 :6091 | 0.2.15 :6100 | 0.10.2 :6798 | 1.2.0 :6807 | 1.2.4 :5506 | 2.3.0 :3554 | 2.14.1 :5169 | 54 `v0.23.3:hermes_cli/config_defaults.py:2666` |
| 0.23.4 | `v0.23.4:uv.lock` | 6.0.3 :5663 | 0.18.16 :6091 | 0.2.15 :6100 | 0.10.2 :6798 | 1.2.0 :6807 | 1.2.4 :5506 | 2.3.0 :3554 | 2.14.1 :5169 | 54 `v0.23.4:hermes_cli/config_defaults.py:2665` |
| 0.23.5 | `v0.23.5:uv.lock` | 6.0.3 :5663 | 0.18.16 :6091 | 0.2.15 :6100 | 0.10.2 :6798 | 1.2.0 :6807 | 1.2.4 :5506 | 2.3.0 :3554 | 2.14.1 :5169 | 54 `v0.23.5:hermes_cli/config_defaults.py:2665` |
| 0.23.6 | `v0.23.6:uv.lock` | 6.0.3 :5407 | 0.18.16 :5835 | 0.2.15 :5844 | 0.10.2 :6542 | 1.2.0 :6551 | 1.2.4 :5250 | 2.3.0 :3329 | 2.14.1 :4925 | 56 `v0.23.6:hermes_cli/config_defaults.py:2663` |
| 1.0.0 | `v1.0.0:uv.lock` | 6.0.3 :5410 | 0.18.16 :5838 | 0.2.15 :5847 | 0.10.2 :6545 | 1.2.0 :6554 | 1.2.4 :5253 | 2.3.0 :3332 | 2.14.1 :4928 | 57 `v1.0.0:hermes_cli/config_defaults.py:2663` |
| 1.0.1 | `v1.0.1:uv.lock` | 6.0.3 :5402 | 0.18.16 :5830 | 0.2.15 :5839 | 0.10.2 :6528 | 1.2.0 :6537 | 1.2.4 :5245 | 2.3.0 :3324 | 2.14.1 :4920 | 57 `v1.0.1:hermes_cli/config_defaults.py:2660` |
| 1.0.2 | `v1.0.2:uv.lock` | 6.0.3 :5402 | 0.18.16 :5830 | 0.2.15 :5839 | 0.10.2 :6528 | 1.2.0 :6537 | 1.2.4 :5245 | 2.3.0 :3324 | 2.14.1 :4920 | 57 `v1.0.2:hermes_cli/config_defaults.py:2660` |

## 4. Reproduction recipes and evidence

### YAML: select both a data reader and an emitter

**P — PyYAML 6.0.3.** Pin exactly the locked version, not a purported equivalent range. For config use `yaml.load(stream, Loader=getattr(yaml, 'CSafeLoader', None) or yaml.SafeLoader)`; for setup profile `_load_yaml_dict` uses `yaml.safe_load`. This is the PyYAML schema (e.g. yes/no/on/off, not bare y/n as booleans; repeated ordinary keys last value wins). UTF-8 files. The C loader can be absent; selecting it does **not** select a C writer. `v2026.8.3:utils.py:465–480`, `v2026.8.3:hermes_cli/config.py:2959–2960`, `v2026.9.24:utils.py:607–615`, `v2026.9.24:hermes_cli/profiles.py:575–581`.

Use the following emission contract, not `safe_dump` with its default sorting and indentless lists (`v2026.8.3:utils.py:287–310,325–361`, `v2026.9.7:utils.py:247–275`, `v2026.9.24:utils.py:403–431`):

```python
class IndentDumper(yaml.SafeDumper):
    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)

text = yaml.dump(data, Dumper=IndentDumper, default_flow_style=False,
                 sort_keys=False, allow_unicode=True)
```

No added representer, quote preservation, forced scalar style, explicit document start/end, or explicit indent/width (effective 2 and 80). For ordinary mappings expect final LF, `null`, `true`/`false`, `[]`/`{}`. Multiline strings use the emitter's scalar analysis, typically single-quoted with blank continuation lines or double-quoted escapes, not mandated literal blocks. Do not retain source quote marks, flow notation or comments. A new ordered plain mapping is essential. The old strip algorithm used None as its drop sentinel: **even explicitly preserved null children can disappear**. From 0.21.5 a distinct sentinel permits genuine preserved nulls (`v2026.8.3:hermes_cli/config.py:2714–2747`, `v2026.9.7:hermes_cli/config.py:1726`, `v2026.9.24:hermes_cli/config.py:1718–1730`).

**B — bridge at 0.21.5.** Obtain desired values with P, but read original text separately with fresh ruamel.yaml 0.18.17 `YAML(typ='rt')`, `allow_duplicate_keys=True` on the layout tree, no forced resolver. Its ordinary duplicate handling is not the semantic last-wins projection: merge the desired mapping back into the retained slots. Set `width=2**31-1`, `preserve_quotes=True`, `allow_unicode=True`, `default_flow_style=False`, `indent(mapping=2, sequence=4, offset=2)`. Do not set version, explicit_start or sort the mapping. `v2026.9.24:utils.py:439–467,517–596`.

**R — 0.21.6 onward.** For semantic input switch to fresh ruamel.yaml 0.18.16 `YAML(typ='safe', pure=False)`, `.version=(1,1)`; retry fresh `pure=True` on YAMLError. Reject duplicates; bare y/n now resolve as booleans. Config read uses UTF-8-sig. On output load original UTF-8 text with B's RT settings except leave duplicate rejection on and set `.Resolver` to a `VersionedResolver` subclass whose `processing_version` property returns `(1,1)`. Do **not** set `.version=(1,1)` on the writer: it can add a directive. No forced `---`, no RT representer added. RT retains eligible original styles including flow collections, quotes, block scalars and comments, not arbitrary whitespace or BOM. For fresh values expect empty null after a colon, lowercase booleans, `[]`, `{}`, new ordinary multiline string double-quoted with escaped LF; use the actual emitter including for quoted or folded source scalars. `v0.21.6:hermes_cli/config.py:1922–1923`, `v0.21.6:hermes_yaml.py:15–38,86–98`, `v0.21.6:utils.py:447–459,508–587`, `v1.0.2:hermes_cli/config_backend.py:227–230`, `v1.0.2:hermes_yaml.py:18–22,61–80,187–197`.

The distinct *plain* `atomic_yaml_write` after this switch uses `YAML(typ='safe',pure=True)` with 1.1 resolver, width 80, 2/4/2, block, Unicode, `sort_base_mapping_type_on_output=False` for its defaults. From 1.0.1 safe dump registers a dict-subclass multi-representer converting to `dict` before `represent_dict`. Do not transplant this onto the config RT writer. `v0.21.6:utils.py:429–435`, `v0.21.6:hermes_yaml.py:62–78`, `v1.0.1:hermes_yaml.py:108–121`, `v1.0.2:utils/files.py:559–565`.

**Merge B/R.** Use the existing CommentedMap or construct one from `data or {}`. Visit desired items in order. Update existing mappings recursively, sequences by position (append new, truncate surplus); assign only if unequal or bool/non-bool distinction differs. New mapping keys append. Delete omitted keys after assignments. Convert new dict/list/tuple recursively to CommentedMap/CommentedSeq; string values whose lowercase is `y n yes no true false on off null ~` become DoubleQuotedScalarString, not a blanket double-quote rule for keys. Dump the **whole tree** even for a single change. Dotted key edit is distinct: use target greedy literal match/splitting, delete for None. `v2026.9.24:utils.py:517–596`, `v0.21.6:utils.py:461–587`, `v1.0.2:utils/files.py:727–805,809–877`.

**R+ — 1.0.0 onward.** Copy the small tagged algorithms together. Recurse only into matching **nonempty** collections; handle changed empty containers by replacement. Following comment lines at the deepest last entry (map slot 2, sequence slot 0) migrate to the new tail; keep the own inline portion. Removal gives following lines to previous sibling or prepends to next key, sequence resizing detaches and restores the tail. Before dump relocate between-key-and-empty-value comments after the value, force empty flow style, clear shared duplicate tokens. Override RoundTripEmitter `expect_first_flow_mapping_key`: clear `no_newline` after an empty mapping closes at flow level zero. Serialize in memory, compare semantic reload then RT fallback; distinguish bool/int, equal NaNs, sequence list/tuple, tag/value. Refuse nonfaithful output. 1.0.1 extracts shared serializer for exclusive creation too (`v1.0.0:hermes_yaml.py:131–196`, `v1.0.0:utils/files.py:592–717,826–867`, `v1.0.1:utils/files.py:671–724,880–903`, `v1.0.2:hermes_yaml.py:132–197`, `v1.0.2:utils/files.py:582–668,838–877`).

**Help text.** Append verbatim, not line-by-line reconstruction: `_SECURITY_COMMENT` if `(security or {}).get('redact_secrets') is None`; then `_FALLBACK_COMMENT` unless the fallback dict or some list entry has truthy provider **and** model. Include literal leading blank lines. Through 0.21.4 full saves regenerate them; B/R full saves only if creating (absent or `.strip()` empty, not comment-only). Thus old help can survive a library change. Literal UTF-8 byte lengths and SHA-256 prefixes computed from tagged assignments:

| Constant | Tags | Bytes / hash prefix | Source |
|---|---|---|---|
| Security | floor–0.21.5 | 813 / `1b9aed36956a4f` | `v2026.8.3:hermes_cli/config.py:3430,3598–3614`, `v2026.9.24:hermes_cli/config.py:2337,2394–2403` |
| Security | 0.21.6–end | 510 / `6d97ed6e1e542f` | `v0.21.6:hermes_cli/config.py:2394,2444–2453`, `v1.0.2:hermes_cli/config.py:2076,2126–2135` |
| Fallback | all | 1088 / `84cca7327df6bb` | `v2026.8.3:hermes_cli/config.py:3448`, `v1.0.2:hermes_cli/config.py:2087` |

**Pre-dump deltas.** Move root max_turns only if nested absent, pop root. Through 0.21.4 normalization can introduce `agent: {}`; from 0.21.5 avoid that sparse insertion. Model fold: promote scalar default, fill missing nested provider/base_url/context_length from roots in that order, remove roots and api_base aliases; promote nested model/name. From 0.20.2 flatten dict-valued default/model/name first; from 0.21.4 coerce nonnull nonstring provider. Restore eligible snapshot fields in target path order, not an entire old YAML. For exact truth tests see [turns](config.md#config-turns-canonicalize), [model](config.md#config-model-canonicalize), [restore](config.md#config-model-snapshot-restore), `v2026.8.3:hermes_cli/config.py:2746–2858`, `v2026.8.16:hermes_cli/config.py:2872–2982`, `v2026.9.21:hermes_cli/config.py:1766–1848`, `v2026.9.24:hermes_cli/config.py:1828–1838`, `v1.0.2:hermes_cli/config_model_section.py:12–103`, `v1.0.2:hermes_cli/config_migrations.py:1149–1164`.

### Non-YAML recipes

For J, serialize to str with U options and test UTF-8 encoding **before** writing, retry with ASCII only in the §2 variants. For A/U/D use Python 3.14 `json.dumps` with exactly the table's settings, retaining default `allow_nan`, no extra LF except named exceptions. For sorted variants sort recursively in the encoder. Keep original ISO string when checking idempotence; use a supplied target clock on genuine saves. Dictionary order, float repr, integer limits, Unicode errors, datetime conversion, OS newline policy and mode/umask are inputs, not file layout to detect. For TOML and line files use §2 directly. For transfer use byte copy/rename except the dashboard's explicit text copy. Where a literal is referenced, copy the target's evaluated string with provenance, not its Python source quotes. No runtime source lookup or Hermes import.

### Golden checks

G = `<golden>/lineages/<seed>/<stage>/home.tar`, member `home/<path>` and `home/profiles/fixture/<path>` where present. All valid cells in `lineages/SUMMARY.md:5–39`, including diagonal seed stages. Read regular files directly with tarfile, no extraction. Offline isolated `uv run --no-project --python /usr/sbin/python3.14 --with ruamel.yaml==0.18.16 python -I`, CPython 3.14.10, SQLite 3.54.1, ruamel **without** libyaml. Literal data taken with AST, no application import. Counts are file observations, not distinct contents. Comparisons are unmasked bytes; unchanged does not prove a writer was not called. `lineages/VOLATILE.md` flags clock-dependent good names; the checks below test contents separately.

| Observation over 561 archives | Result | What was actually compared |
|---|---|---|
| G `config.yaml`, floor–0.21.4 | **IDENTICAL** 156 same-stage, 104 changed edges | Parse, assert only stamp and agent.clarify_timeout in that order, emit those decimal lines with two-space child indent and both target literals. Restricted emitter **not** execution of PyYAML. |
| G `config.yaml`, 0.21.5 | **IDENTICAL** 26 same-stage, 24 changed edges | B layout settings on available 0.18.16, not the locked 0.18.17. No duplicate/ambiguous input in this shape. |
| G `config.yaml`, 0.21.6–end | **IDENTICAL** 940 same-stage, 320 changed edges | R editor settings, 1.1 resolver, scalar assignment only. No R+ special case required. |
| G `config.yaml`, all edges | **IDENTICAL** 608 unchanged; 448 changed reproduced | Set stamp to §3 on changed edges; at 0.23.1 also change integer 3600 to 90 (`v0.23.1:hermes_cli/config_migrations.py:876–881`). Mode 0600. |
| G `backups/config/config.yaml.good.*` | **IDENTICAL** 3652 to same-lineage observed config bytes; **IDENTICAL** 432 to inferred intermediate | Intermediate test: substitute `clarify_timeout: 90` for `clarify_timeout: 3600` without advancing stamp. Mode 0600. Not a test of name selection, pruning or timing. |
| G `cron/jobs.json` | **IDENTICAL** 1122 parse/dumps, 1056 unchanged edges | A at floor, U thereafter, original timestamp, 0600. No changed jobs pair or test of live clock. |
| G `SOUL.md` | **IDENTICAL** 1122 to target literal, 14 changed at 0.21.0, 1042 unchanged edges | Compare whole target bytes; root 0600, profile also observed 0644 before stock replacement. No #41 fixture. |
| G `profiles/fixture/.env` | **IDENTICAL** 561 to seed literal, 528 unchanged edges | Profile only, 0600. No exercise of secret edits, Relay or encoding repairs. |
| G `cache/schema_columns.json` | **IDENTICAL** 1120 parse/dumps and 1120 independent DDL builds | SHA-256 + in-memory schema recipe, 344 changed existing pairs, 710 unchanged, 0600. Includes 0.20.1 additions. |
| G `kanban/boards/sample/board.json` | **IDENTICAL** 561 A +LF, 528 unchanged edges | Negative control only, 0644. Not proof of a conversion writer. |

For example, `G(0.20.0,0.21.3)` contains good copies of stamps 42 and 44. `G(0.20.0,0.23.1)` contains **both** 52/3600 and 52/90, with 53/90 live. `G(0.20.0,1.0.2)` still ends in the old fallback help. All lineages changed config only on entering 0.20.1, 0.20.2, 0.20.5, 0.20.6, 0.21.1, 0.21.2, 0.21.3, 0.21.4, 0.21.5, 0.21.6, 0.22.1, 0.22.6, 0.23.1, 0.23.3, 0.23.6 and 1.0.0 where the edge exists. No differing byte in the listed checks. Separately, a synthetic 0.18.16 R probe emitted blank null, `true`, `false`, `{}`, `[]`, `"a\nb"`, `'Y'`, `'010'` as sequence items. This checks emitter behavior only.

## 5. Helper gaps

Paths relative to `upgrade-tool/src/hermes_upgrade/lib/`. The writer policy belongs to the target operation. Test `needed` first, then choose a complete serializer and mode; do not make a layout-preserving dump the default migration write.

| Helper | Reuse | Missing or wrong for a real save |
|---|---|---|
| `yamlio.py:41–109,122–131,184–211,241–262` | Semantic reader variants, duplicate checks, edit tracking, original bytes for no write. | Infers indentation and projects splices onto original lines. P must instead discard trivia and emit IndentDumper + optional help. B/R need distinct semantic and layout parses, fixed 2/4/2, exact merge and R+ comments/readback. A changed scalar is not license to leave every other line byte-identical. Add stamp/default stripping at pass layer. |
| `jsonio.py:16–35,55` | Explicit Style can express A/U/D and compact intent. | Default adds LF; style detection wrong on rewrite. Add recursive sorting, `default=str`, J retry, per-writer LF, and separate payload builders/clock. Do not parse/dump dashboard copies. |
| `envfile.py:55–64,89–149,150–end` | `decode_input` covers BOM/replacement/refusal and UTF-16 force. Physical lines useful; preserve raw bindings on special delete. | Generic set edits last and preserves syntax. Need first whole-line replacement, case/spacing spans, all-match removal, normalized line comparison, NUL startup repair, Relay prefix and quoted path, binding spans and no-translation mode. |
| `textio.py:18–35,43–end` | Physical line splitting and original envelope for no-op. | Mixed-end restoration and BOM retention wrong for ordinary writes. Add explicit universal-read/native-write and verbatim policies, independently specify final newline, literal, copy, append and inode mode. |

`home.write_bytes` or equivalent must stage exact bytes; change staged modes separately, not original inodes. Keep logical intermediate versions for backup decisions. See [DESIGN §5](../DESIGN.md) and [PASSES](PASSES.md#1-pass-list).

## 6. UNKNOWN and limits

- **No `auth.json` in this matrix.** A separate member-name scan of all 561 G archives found no auth, shared Nous, MCP, pairing, mirror, suggestions, gateway intent, Relay, receipt or achievement file. Their writers are source-only. The sample does not establish duplicate, alias, custom-tag, mixed-ending, non-ASCII credential or malformed-input parity.
- Offline cache lacked **PyYAML 6.0.3, ruamel.yaml 0.18.17 and tomli-w 1.2.0**. No downloads. General early YAML and bridge byte parity, TOML output and dependency availability on every required architecture are **UNKNOWN**. Do not infer cross-version equivalence from unchanged simple fixtures. Candidate approach: exact PyYAML pin or isolated pure-Python emitter, separate bridge implementation if differential testing requires it; validate licensing and platform support before adding anything. 0.18.16 is the only ruamel actually exercised.
- **UNKNOWN** without the deployed optional Relay implementation and validator: concrete nested SDK payload order/defaults and which TOML branch ran. **UNKNOWN** for arbitrary MCP client models without matching SDK/Pydantic projection. No broad equivalence claim for Unicode, floats, aliases, C-vs-pure parsing or other Python builds. No Windows, macOS or mobile run.
- Clock, owner, umask, mode exemptions, syntax failures, symlink/permission failures, directory enumeration winners, provider/installer state, process-only routing and environment facts are not recoverable from a serializer. Use evidence or report owed work; never borrow the research machine's settings. No exact replay of spontaneous timestamps, generated identities or name collisions. Lock files are coordination, not success markers: e.g. `G(0.20.0,0.21.6)` has an empty profile `.env.lock` 0644 even though `.env` did not change; Windows can require a byte (`v1.0.2:hermes_cli/config.py:2275–2301`, `v1.0.2:hermes_cli/auth.py:655–668`).
- No separate conversion writer identified for an additional Desktop preference/state JSON, TOML other than Relay, or Markdown other than SOUL. Those inventory names are not by themselves operations. Installer-only side effects, service recovery, full snapshot production, SQLite record serializers and application-only stores are not claimed as reproduced. Any writer outside the indexed passes is **UNKNOWN**, not a reason to rewrite an unrecognized file.
