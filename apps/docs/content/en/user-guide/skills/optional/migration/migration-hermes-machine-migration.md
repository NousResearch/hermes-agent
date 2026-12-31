---
title: "Hermes Machine Migration — Use when migrating Hermes + sessions across machines/OS"
sidebar_label: "Hermes Machine Migration"
description: "Use when migrating Hermes + sessions across machines/OS"
---

<!-- This page is auto-generated from the skill's SKILL.md by apps/docs/scripts/generate-skill-docs.py. Edit the source SKILL.md, not this page. -->

# Hermes Machine Migration

Use when migrating Hermes + sessions across machines/OS.

## Skill metadata

| | |
|---|---|
| Source | Optional — install with `hermes skills install official/migration/hermes-machine-migration` |
| Path | `optional-skills/migration/hermes-machine-migration` |
| Version | `1.1.0` |
| Author | Jinxiang Wang / 王进祥 |
| License | MIT |
| Platforms | macos, linux, windows |
| Tags | `migration`, `hermes`, `profile`, `session`, `resume`, `cross-platform` |

## Reference: full SKILL.md

:::info
The following is the complete skill definition that Hermes loads when this skill is triggered. This is what the agent sees as instructions when the skill is active.
:::

# Migrating Hermes to Another Machine (esp. cross-OS, e.g. Windows→Ubuntu)

Two parts — never conflate them: the **Hermes brain** travels via profile export/import; the **project work files** travel via git clone + tar/rsync copy. Never stuff hundreds of GB of project files into a profile export.

A Chinese version lives alongside this file as `SKILL.zh.md`.

## When to Use

- The user wants to move Hermes (agent state + projects) to another machine, especially cross-OS (Windows↔Ubuntu/Linux/macOS).
- They want to trim/export a profile to another machine.
- They want to safely test a profile import (sandbox-isolation is possible — see Pitfalls).
- Migrated sessions must become searchable and resumable on the target.

## Quick Reference

| Task | Method |
|---|---|
| Export the brain | `hermes profile export <name>` → `~/.hermes/profile-exports/<name>-<ts>.tar.gz` |
| Import the brain | `hermes profile import <file>.tar.gz --name <new>` (never `default`), then `hermes profile use <new>` |
| Project files (git remote) | `git clone --recurse-submodules -b <branch> <remote>` on target |
| Project files (no git / Windows source) | tar-over-ssh per folder (Windows git-bash has no rsync) |
| Make sessions searchable | merge source `state.db` rows into target `state.db` (JSONL alone is NOT searchable) |
| Fix resume on target | migrate receipts + align 3 cwd fields + rewrite credential home/profile + `sessions adopt` |
| Move a LIVE session across machines | marketplace `ctx_handover` (`/handover to/take/export→import`) |

## Procedure

### Part 1 — The Hermes brain (profile)

```bash
hermes profile export <name>            # → ~/.hermes/profile-exports/<name>-<ts>.tar.gz
# on target: hermes profile import <file>.tar.gz --name <newname>   # cannot be `default`
#            hermes profile use <newname>   # make it the sticky default
```

**The export contains only the user surface** (`_DEFAULT_EXPORT_INCLUDE_ROOT`): config.yaml / SOUL.md / memories / skills / sessions / cron / scripts / plugins. **Deliberately excluded**: `.env`, `auth.json` and other credentials, `state.db` (the session index), `logs/`, code repos. Secrets do not travel with the export → reconfigure on target with `hermes model` / `hermes setup` / `hermes auth`. **Note**: the exported `sessions/` JSONL are just **transcripts** — the target's `session_search` reads the target's own `state.db` (SQLite+FTS5) and will **not** auto-index these JSONL → after a pure export/import, past sessions are **not searchable** on the target (session-history pitfall in Part 3).

**Trimming skills (cross-OS migration)**: the source `skills/` is a **mixed flat + category-subdir** layout (e.g. `skills/autonomous-ai-agents/hermes-agent`, `skills/software-development/windows-gitbash-quirks`). **Scan recursively by SKILL.md** and judge each skill individually — do not just look at top-level dirs (that treats a whole category folder as one skill and misses nested Windows-only skills).
- Exclude `.archive/` (archived) and `.hub/` (hub-managed state; the target reinstalls via `hermes skills install`).
- Strip regenerable runtime state: `node_modules`/`.git`/`__pycache__`/`.venv`/`.locks`/`*.lock`/`*.pyc` (often the vast majority — e.g. one skill's tools/node_modules was 302MB).
- Platform filter: read each skill's frontmatter `platforms:` as the hard signal; `platforms:[linux,macos,windows]` is cross-platform → **keep**; exclude only windows-only or strongly Windows-specific ones (wps/wix/msvc/mingw/git-bash). List heuristic-misjudged boundary skills for the user to decide.

**Cross-OS must-fix**: config.yaml's `model.base_url` (often points at local inference like `localhost:8080`), `terminal.cwd`, and paths in `projects.db` are all source-OS → on the target re-run `hermes model` + fix cwd + re-point paths in Desktop Projects.

### Part 2 — Project work files (do not bundle)

- Has a git remote → on target `git clone --recurse-submodules -b <branch> <remote>` (a private Gitea needs credentials first; a third-party mirror like ghfast.top can replace a direct connect).
- Non-git data dirs → rsync copy, excluding `node_modules/.git/__pycache__/.venv/*.pyc`; do not copy large model weights (tens of GB) — re-download on target via ModelScope/HF.
- **A Windows source has no rsync (tested)** → use **tar-over-ssh per folder**: `tar cf - -C <srcroot> <excludes> <rel> | ssh host 'tar xf - -C <dstroot> && echo __REMOTE_OK__'`. Capture output with command substitution + `case "$out" in *__REMOTE_OK__*)` to judge success — **do not use `grep -q`** (it exits on first match → upstream SIGPIPE → with `pipefail` this gives false negatives). Idempotent + resumable; exclude `node_modules/.venv/venv/__pycache__/*.pyc/.pytest_cache/.mypy_cache`, **keep `.git`** (a faithful transfer — preserves unpushed branches/submodules). Chinese paths pass through as UTF-8 fine (Linux unpacks normally). Run in background + `notify_on_complete`; check liveness with process_manage poll (git-bash `kill -0 <winpid>` is a false negative — do not trust it).
- **Make the target Hermes "open it and see the migrated projects"**: if the target **already has a working Hermes** (its own auth.json/identity), **do not** import a whole profile over it; instead **append the projects into the target's existing `~/.hermes/projects.db`**: per project INSERT `projects` (new unique `p_`+8hex id, slug/name from source, `primary_path` remapped to the target path) + `project_folders` (is_primary=1) + `project_agents` (profile='default'); the source's "extra subdirectories" become is_primary=0 project_folders under the parent project. The script must: **`shutil.copy2` a backup first → single transaction → INSERT only (skip same slug) → check the delta after → auto-restore the backup on exception**; when the target has no sqlite3 CLI use `ssh host python3 -X utf8 - <<'PYEOF'` (feed stdin; `-X utf8` preserves Chinese read/write). If the target Desktop does not show them immediately after registration, reopen/restart its Desktop (it may cache the project list at startup).
- **Tell the user the cost of excluding regenerables**: stripping `node_modules/.venv` → those projects need `npm install`/`pip install` (per their package.json/requirements) to run on the target; keeping `.git` → local unpushed branches/uncommitted state travel along. Large model weights (tens of GB) are not migrated by default — re-downloading via ModelScope/HF on the target is cheaper.
- **Target already has a working Hermes → the brain gets an additive merge, not a whole-package overwrite** (user correction: do not create a separate profile; merge into the existing one). **Back up first** the target's `memories/skills/sessions/config.yaml/SOUL.md/projects.db` as rollback points; **never touch** the target's working `config.yaml` (its model/provider), `auth.json`, `.env`, `projects.db` (already registered), or `SOUL.md`. **skills** dedupe at directory level — a same-name skill **keeps the target version** (user preference); only add source-exclusive ones; **after staging, re-scan the staged set by name/content for platform-locked items** (the exclude set goes stale: a new skill added to the source `skills/` after categorization slips through — this once leaked a Windows-only skill, caught by a post-hoc name scan). **memory** dedupe-merge into one clean file, **facts copied verbatim** (do not rewrite personal memory — zero tolerance for errors), remove `[A]/[B]` stitching scaffolding + verbose disclaimers, and **annotate machine-specific facts by host scope** (target OS vs source OS, e.g. `[Ubuntu local]` / `[Windows source, reference only]`) to avoid cross-machine contradictions; back up the pre-merge version before overwriting. **SOUL/persona**: before swapping or merging, **compare both sides** — the source `SOUL.md` may be an **unmodified default template** (all comment examples, no persona body) while the target is already a real customized persona; **do not downgrade the target's customized persona with the source's empty template**; when the source has nothing to merge, keep the target's.

### Part 3 — Session history migration (make migrated sessions searchable)

**Pitfall (tested + official docs)**: copying `sessions/*.jsonl` to the target does **not** make history searchable — `session_search` only queries `state.db` (the SQLite+FTS5 index); JSONL is just transcripts. Hermes has **no clean verb to "pour external .jsonl into state.db"** (`hermes sessions import` only takes Claude Code/Codex sessions; `hermes sessions recover` only rebuilds a corrupt state.db into another output db). Making migrated sessions searchable = **merge the source state.db's session/message rows into the target state.db + rebuild the FTS index**. But the official docs explicitly state that **rewriting state.db while any Hermes process writes it** (gateway/Desktop/cron all hold it) triggers WAL-refusal or even corruption → **stop all target Hermes processes first** (a downtime window) + accept the risk. Default recommendation: **.jsonl kept as a transcript archive (not searchable); past-work recall covered by the merged MEMORY** (more practical than raw transcripts); do the state.db merge only when the user explicitly agrees + arranges a target downtime window.

**Safe merge method that tested successfully (under downtime + backup)**:
1. Source side: read-only extract the target session rows into a small carrier db — `sessions` + `messages` + **the `system_prompts` rows those sessions reference** (because `sessions.system_prompt_hash→system_prompts.hash` has an FK; omitting them leaves dangling FK violations).
2. scp the carrier to the target.
3. Target: **back up `state.db`+`-wal`+`-shm` as a trio first** (one image — do not just cp state.db), then **dry-run on a copy before touching the real one** (verify: `PRAGMA integrity_check`=ok, `PRAGMA foreign_key_check`=0, `hermes sessions stats` shows the post-merge total).
4. Merge: target state.db `ATTACH`es the carrier; insert order **system_prompts→sessions→messages**; **map by column name** (both sides share schema_version but column order may differ); for `messages` **do not insert id** (AUTOINCREMENT reallocates); the target's existing triggers (messages_fts_insert/trigram/rare_rows etc.) **auto-build the FTS index** (no manual rebuild needed).
5. Pitfall: this sqlite **rejects schema-qualified column names `e.col`** (errors `no such column: e.id`) — use **table-name-qualified `sessions.col`** or unqualified; `system_prompts` uses `INSERT OR IGNORE` (skip on a hash collision with the target's existing).
6. Source sessions with an empty `display_name` show '—' in `sessions list` (only the title is empty; content is still searchable).
7. Finish by restarting the target gateway (+Desktop) to refresh the UI.

Tested: 12 sessions / 1279 messages merged → 18 sessions, FTS 1872, 0 FK, integrity ok, Hermes `sessions stats/list` confirms.

**Re-home project_id + cwd so migrated sessions group by project on the target**:
- Sessions with `project_id IS NOT NULL` are "project sessions" (`project_id=None` are general sessions — not tied to a project, not in the `.jsonl` either). Source sessions carry the **source projects.db's old `p_` id**; the target projects.db regenerates **new `p_` ids** → old ids do not match → Desktop does not group by project. Fix: align by **slug/name** and `UPDATE sessions.project_id` from the source id to the target id (requires a matching slug on both sides; sessions of excluded projects have nowhere to go — leave them general).
- **But project_id alone does not group — the workspace follows `cwd`**: a session only aggregates under a project when its `cwd` matches the project's `project_folders.path` (normal sessions have `cwd`=the project folder — as proof). So migrated project sessions must **also re-home `cwd`** (`UPDATE sessions SET cwd=?` per the project_id's project_folders primary path; source-OS path→target path). Only after re-homing `cwd` does `sessions list`'s Workspace column show the target project name + opening the project reveals its history (with only `project_id` changed, the Workspace still shows the source-OS dead path + does not group).
- **To reach parity with the source machine's project sessions, the criterion is `cwd` landing in the project folder, NOT `project_id`** (filtering by `project_id IS NOT NULL` misses sessions whose cwd is in the folder but project_id=NULL — tested: this misses over half). Desktop on both sides also **auto-filters subagents** (title `Subagent:` / id `run_`) → so migrate the **full cwd set** (all sessions under the project folder, including subagent runs — Desktop filters them out, so migrating them costs nothing) + re-home each `cwd` to the target project folder (`UPDATE ... SET cwd=target_folder WHERE cwd lands in source_folder`) → the per-project cwd count then equals the source. **Hard acceptance criterion = per-project `cwd`-under-folder counts equal on both sides** (not the total session count); projects the target does not have (excluded) — their sessions have nowhere to go, skip them; source-folder paths / target-folder paths / target project ids are mapped by **slug alignment**.

### Part 4 — Resume repair on the target (migrated ≠ resumable)

**🔴 "Migrated ≠ resumable"**: local session resume relies on the `state_meta` receipt `gateway.local_policy.v1:<sid>` (it embeds `profile_id`=the home path that minted it, `principal_id`=the OS-user SID, `route`, `entry.origin`, `policy.cwd`), and the session id + receipt identity are the **sha256 of `(home, principal_id, request_id)`** → **never rewrite profile_id/request_id** (changing them breaks the hash — issue #173976). A Windows→Linux migration also binds `policy.cwd=C:\…` (on POSIX `Path('C:\').is_absolute()=False` → `restore_policy` refuses it, #154192) + `config_secret_ref` bound to the Win home → resume reports `storage_unavailable`/`profile_mismatch`; **"the OS user also changes (SID→uid)" is an open case** (#146480→PR #161542; main only fixed the same-user home move `67c9a47c`).

Official verbs (v1.1.1 tested report/dry-run): `sessions adopt` (adopts pre-gateway/routing-less chats, mints a receipt under the current authority — may backfill receipts for the routing-less batch but cannot fix cwd/config_secret_ref), `repair-routing` (re-stamps stranded routing — here only 1 of 34 was fixable), `repair-profiles` (cross-profile settle — here 0 findings), `recover` (canonical rebuild); **there is no `move`**; the official tool for moving **LIVE** sessions across machines = the marketplace **`ctx_handover`** (`/handover to/take/export→import`).

**✅ Tested rescuable (v1.1.1 walked through — do not declare it dead prematurely)**:
1. Migrate the source machine's `state_meta` `gateway.local_policy.v1:<sid>` (+`gateway.local_legacy.v1:<sid>`) receipts to the remote, and align **three cwd fields** — `policy.cwd` / the `TERMINAL_CWD` inside `policy.terminal_json` / the `cwd` inside `policy.request_json` (`C:\work\X`→`/home/<you>/work/X`, `C:\Users\<you>`→`/home/<you>`); **never touch `profile_id`/`principal_id`/`request_id`** (the session id = the sha256 of the three — changing them breaks the hash). v1.1.1 no longer validates home-path equality (#146480 fix `67c9a47c`), so a residual Win home/SID in the receipt **does not block** resume; the real blocker is `gateway/session_policy.py`'s `terminal_json.TERMINAL_CWD != policy.cwd` (it reports "TERMINAL_CWD does not match the stored cwd"; the bare storage_unavailable is its wrapper).
2. Pre-gateway old chats with no receipt but an empty `session_key` → `hermes sessions adopt` (resume once + mint a receipt under the current authority) catches another batch.
3. **Credential layer** (only blows when running a turn — loading cannot detect it): the receipt's `policy.config_secret_ref`=`profile-config-v1:{home,profile,bound,entries}`, whose `home`/`profile` bind the minting machine's HERMES_HOME → running a turn on another machine reports `launch_credentials_unavailable (home:…belong to another home)` (`session_policy_credentials._check_scope` compares home/profile first); the fix = rewrite `home`/`profile` inside the ref to the remote HERMES_HOME (e.g. `/home/<you>/.hermes`) + kill the gateway to clear the policy cache (`adapter.policies` caches the old ref). The `entries` (voice/feishu/mcp keys) missing/differing on the remote → only dropped (a warning, non-routing, non-fatal); model keys mostly go through `key_env` (an env var), not into entries → unaffected.
4. Verification **must run a real turn**: `(echo message; sleep 60) | hermes chat --resume <sid> --no-restore-cwd` (keep stdin open — do not let it EOF instantly or the TUI will not submit); `hermes --resume </dev/null` only loads history and cannot detect cwd/credential errors. Finish with `sessions adopt --dry-run` → it should report zero.

Tested: 122 sessions → **70 resumable** (the rest never had receipts on the source either — read-only + searchable, consistent with the source). Only use the marketplace `ctx_handover` for moving **LIVE** sessions across machines (its Windows export is not end-to-end tested).

## Pitfalls

- **`hermes profile import` honors `HERMES_HOME`** (field-tested correction; older docs said the opposite): resolution chain `import_profile → get_profile_dir → _get_profiles_root → get_default_hermes_root → _hermes_root_of` — when `HERMES_HOME` points **outside** `~/.hermes`, that directory becomes the root (profile lands in `$HERMES_HOME/profiles/<name>`, wrapper in `$HOME/.local/bin/<name>`); only an **unset** `HERMES_HOME` or one **inside** `~/.hermes` falls back to the real `~/.hermes`. Sandbox-testing an import **is possible**: `HOME=$TMP/fh HERMES_HOME=$TMP/ch hermes profile import x.tar.gz --name t` lands in `ch/profiles/t` + `fh/.local/bin/t`, leaving the real `~/.hermes` untouched. "Pollutes the real environment" only holds when `HERMES_HOME` is unset or inside `~/.hermes`.
- An imported profile may be **absorbed into the running default gateway (multiplexer)**, so the long-lived gateway process **holds that profile's `state.db` handle** → `hermes profile delete <name>` reports `WinError 32 / Device or resource busy`, and profile list shows `delete incomplete`.
- **Cannot fix from inside the session**: running `hermes gateway restart/stop` inside the gateway process is blocked by Hermes's guard ("cannot restart the gateway from inside the gateway process … would kill this command"). Finish by having the **user run `hermes gateway restart` in a normal terminal outside the gateway** to release the handle, then `hermes profile delete <name>` (confirm by **typing the profile name itself**, not y; `yes|` does not work).
- Meanwhile the residual profile is parked/not running, with only a few locked small files remaining — harmless; the next natural gateway restart clears it.
- The profile-delete confirmation is a **typed-token**: `Type '<name>' to confirm` — pipe the profile name (`printf '<name>\n' | hermes profile delete <name>`), not y/yes.
- Windows git objects/read-only files make `shutil.rmtree`/`rm -rf` report PermissionError/Device busy: `os.chmod` to clear the read-only bit first, then delete; files locked by a live process cannot be deleted — that is normal, do not fight it.
- **Rewriting state.db while any Hermes process holds it → WAL-refusal/corruption** → stop all target Hermes processes first (a downtime window) + back up the `state.db`+`-wal`+`-shm` trio.
- **This sqlite rejects schema-qualified columns `e.col`** (`no such column: e.id`) → qualify with the table name (`sessions.col`) or not at all.
- **Do not judge migration parity by `project_id IS NOT NULL`** — it misses sessions whose cwd is in the project folder but project_id=NULL (tested: misses over half). Use the per-project cwd-under-folder count.
- **project_id alone does not group in Desktop — cwd drives it** (the workspace follows `cwd`).
- **A load-only resume test (`hermes --resume </dev/null`) does not catch cwd/credential errors** — run a real turn.
- **Never rewrite `profile_id`/`principal_id`/`request_id`** — the session id = their sha256; changing them breaks resume (issue #173976).
- Do not use `grep -q` on tar-over-ssh output (SIGPIPE false negative with pipefail) — use command substitution + `case`.

## Verification

```bash
# Profile export
gzip -t work.tar.gz && echo OK
tar -tzf work.tar.gz | head          # must be a single top-level dir = the profile name
tar -tzf work.tar.gz | grep -c SKILL.md   # skill count
# Scan banned items by exact path component: .env/state.db/auth.json/.git/node_modules/credentials/excluded-skill-names
#   (do not substring-match — it false-hits .gitignore/.github)
bash -n *.sh                         # script syntax

# Project files — count migratable files on the source with the SAME exclusion rules vs the target's actual count; equal per directory = complete
find <rel> \( -name node_modules -o -name .venv -o -name venv -o -name __pycache__ -o -name .pytest_cache -o -name .mypy_cache \) -prune -o -type f ! -name '*.pyc' ! -name '*.pyo' -print | wc -l
#   == on target: find <dstrel> -type f | wc -l
# (the tar unpack sentinel — `tar xf` exit 0 — is itself strong proof of "not truncated")

# Sessions merge (on a copy first, then the real one)
PRAGMA integrity_check;    -- ok
PRAGMA foreign_key_check;  -- 0 rows
hermes sessions stats      -- shows the post-merge total

# Resume — run a REAL turn (not load-only)
(echo "ping"; sleep 60) | hermes chat --resume <sid> --no-restore-cwd
hermes sessions adopt --dry-run   -- should report nothing to adopt (zero)
# Hard acceptance: per-project cwd-under-folder counts equal on source & target
```

## 6. Script-driven execution + new session-migration pitfalls (tested on a live-session migration)

**Script it — don't make the LLM reason step-by-step**: session migration is a *deterministic* pipeline (extract -> transfer -> merge -> remap -> verify). Write it as a Python script that runs end-to-end; the LLM only sets parameters and reads results — it must NOT reason through each step live (step-by-step reasoning is slow and trips over pitfalls). This skill ships two scripts: `scripts/extract_source.py` (source-side carrier extraction, read-only) + `scripts/migrate_target.py` (target-side merge + full remap + verify, **dry-runs on a copy first and only touches the real db if the dry-run verifies**). Flow: (1) on source `extract_source.py --by-cwd <folder>` -> carrier.db; (2) `scp` the carrier over; (3) on target `migrate_target.py --carrier ... --db ~/.hermes/state.db --hermes-home ... --cwd-map 'SRC=DST' ... --provider ... --base-url ...` (it auto-runs: drain notice -> stop gateway -> backup -> dry-run on copy -> real merge -> remap cwd/credentials/model_config -> verify).

- **Drain before stopping the gateway**: stopping the gateway **interrupts sessions that are mid-turn**. Correct order = confirm no remote session is running a turn (let them finish) -> then stop the gateway -> merge -> restart the gateway to restore. `migrate_target.py` opens with a drain notice (checks the latest `last_activity_at` as a proxy) — confirm idle before proceeding; don't crudely pull the db.
- **model_config is also bound to the source machine** (more insidious than cwd/credentials — only blows when running a turn): a session's `model_config` has `_context_route.base_url` / `gateway_runtime.provider` / top-level `provider` bound to the **source machine's provider** (e.g. a local engine name + `127.0.0.1:8080`), and `_worktrees` bound to source dead paths -> on another machine resume loads fine, but running a turn reports `Unknown provider 'xxx'` / connection errors. Fix (folded into `migrate_target.py`): rewrite provider/base_url to the target's (**copy from a known-working same-model session's model_config on the target**), and drop `_worktrees`.
- **pgrep self-match pitfall**: `pgrep -f 'gateway run'` inside a script matches **the script's own spawned `sh -c` child** (its command line contains the same string) -> a false "gateway won't stop", and you kill in circles. Use the **bracket trick** `pgrep -f "[g]ateway run"` (the regex matches `gateway run`, but the literal `[g]ateway` in the command line is not matched).
- **Huge-session caveat**: a session with hundreds of thousands of tokens (e.g. an ultra-long working conversation), after migration, hits the compression threshold (compression cooldown) + the provider retrying the oversized request when you **continue** it — **the migration itself is fine; it's the session's size**. For active work on the target, **start a fresh session**; keep the huge one as archive/search only.
