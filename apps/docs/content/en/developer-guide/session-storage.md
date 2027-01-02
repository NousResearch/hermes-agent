# Session Storage

Hermes Agent uses a SQLite database (`~/.hermes/state.db`) to persist session
metadata, full message history, and model configuration across CLI and gateway
sessions. This replaces the earlier per-session JSONL file approach.

The agent's gateway is the **only writer of canonical sessions**: `hermes chat`,
the TUI, Desktop (local), the API server, ACP, cron, Bot Chat and Kanban workers are
clients that admit input to its session authority over `/api/ws` (see
[Gateway local sessions](./gateway-local-sessions.md)). Out-of-process managed
workers write through that owner (`RuntimeSessionStore` RPC), never by opening
`state.db` for transcript writes themselves.

Source files: the storage contracts in `persistence/`, the entry point `persistence_assembly.py` (`open_persistence`, `open_persistence_reader`), and the SQLite backend in `persistence/sqlite/` (schema, FTS, search, compression, portability, gateway, ...)

## Hermes home and agent isolation [#hermes-home-and-profile-isolation]

`get_hermes_home()` is the authoritative filesystem resolver for state and
configuration. It uses a context-local override first, then the `HERMES_HOME`
environment variable, and finally the platform default (`~/.hermes` on macOS
and Linux; `%LOCALAPPDATA%/hermes` on Windows). Consequently, the default
database is always `get_hermes_home() / "state.db"`, not a path that callers
should hard-code as `~/.hermes/state.db`.

Named agents are isolated directories: an agent named `coder`, for example,
uses `<default Hermes root>/profiles/coder/` and therefore has its own
`state.db`, configuration, logs, and other agent-scoped state. A process that
creates a database, reads configuration, or starts a child process for a
agent must retain or pass that agent's `HERMES_HOME`; falling back to the
default root mixes the wrong agent's state into the operation.

The CLI bootstrap calls `_apply_profile_override()` before importing the rest
of Hermes. An explicit `--profile`/`-p` resolves that agent and writes the
resolved directory to `HERMES_HOME`. Without an explicit selector, a
agent-specific `HERMES_HOME` is preserved; otherwise the bootstrap can use
the default root's active-agent selection. `HOME` only determines the
platform default used when no context override or `HERMES_HOME` is available.
Changing `HOME` is not a safe way to select a named agent. In particular, a
subprocess that drops `HERMES_HOME` can fall back to the default agent even
when another agent is active, so subprocess spawners should pass
`HERMES_HOME` explicitly.

Use `display_hermes_home()` only for user-facing text. It formats the resolved
home relative to the user's home directory when possible (for example,
`~/.hermes/profiles/coder`); it does not provide a separate resolution rule.

### Test isolation guard

Tests must use a temporary `HERMES_HOME` or an explicit temporary database
path. The live-system guard raises before a test-context process opens a
production `state.db` under the real default Hermes root or a real named
agent, preventing fixture data or SQLite side effects from reaching a live
installation.

`HERMES_STATE_DB_GUARD_BYPASS=1` is a test-only escape hatch for a spawned
child process that genuinely must access the live database. The equivalent
in-process escape hatch is `@pytest.mark.live_system_guard_bypass`. Do not set
either bypass in normal Hermes commands, development shells, or application
configuration: it disables the guard (a hard `RuntimeError`) that protects live
session history, and a shell that exports it hands the bypass to every later
pytest run.

### Desktop agent isolation and compaction generations [#desktop-profile-isolation-and-compaction-generations]

Each named agent stores its transcript in its own `$HERMES_HOME/state.db`,
including when one process (the multiplex gateway, or a `hermes serve`) serves several agents. In-session
agent rebuilds (Bot Chat capability refresh and `tools.configure`) must retain
that session's database handle and bind its agent home during construction.
Releasing the outgoing agent must not close the handle inherited by its replacement.
`tools.configure` resolves configuration from the live session's `profile_home`,
even when the client supplies only `session_id`. Rebuilds prepare model configuration
before allocating a replacement, then install the agent and transfer ownership
together; preparation failure leaves the existing agent responsible for teardown.
Explicit agents that cannot be resolved or whose directory has disappeared fail
before accessing launch configuration or history. A stale `tools.configure`
session ID likewise returns `session not found` without changing configuration;
omitting the session ID still supports the global settings operation.

In-place compaction archives old rows with `active=0` and inserts the retained
context as `active=1` rows. A protected message can therefore legitimately appear
in both generations with identical content and timestamp. Do not delete these
archive rows as duplicates. Diagnose duplicate *live* writes using `active=1`,
and check the database's agent as well as the session ID when investigating
history that appears to revert.



## Codex app-server input ownership

The agent persists an accepted user input before starting its Codex turn. Codex
then projects that input as a leading `userMessage` notification. At the runtime
splice boundary, Hermes excludes only that leading item when it exactly matches
the text serialized into `turn/start`, including rich-input coercion. Later or
nonmatching user events remain intact, as do separately accepted identical turns.
This also applies to synthetic/keyless input; it does not depend on a platform
message ID. Existing historical duplicates are not rewritten. The gateway skips
its transcript write when the agent reports that it owns persistence.

## Gateway exception-path input ownership

A gateway exception can occur before agent construction or after its input reaches
SQLite. The gateway gives the accepted input an owner marker in the existing
`display_metadata` sidecar and passes it through the agent's normal persistence
path. Provider messages never contain this metadata. Platform markers namespace
the inbound message ID by platform, agent, scope, chat, and thread; the original
`platform_message_id` remains unchanged for quote/reply resolution. Keyless turns
receive a fresh marker, even for identical text and timestamps.

The exception writer probes only for that marker, following the published reroute
and canonical live compression successor, then compression ancestors. Active rows
and compaction archives count; undone rows, observed input, and unrelated writers
do not. An unrelated process writing the same session cannot suppress this turn.
No whole-history baseline or archived message-body allocation is needed. Failed
ownership reads do not authorize a speculative append; ordinary history-read
failures retain the existing history-unavailable response.

Normal agent-owned persistence is unchanged. This is failure-writer arbitration,
not universal exactly-once delivery, content deduplication, or a schema migration.
Historical rows are not rewritten; unmarked historical inputs cannot establish
ownership for a redelivered event.

## Architecture Overview

```
~/.hermes/state.db (SQLite, WAL mode)
├── sessions              — Session metadata, token counts, billing
├── messages              — Full message history per session
├── session_model_usage   — Per-model/per-task usage attribution rows
├── messages_fts          — FTS5 virtual table (content + tool_name + tool_calls)
├── messages_fts_trigram  — FTS5 virtual table with trigram tokenizer (CJK / substring search)
├── state_meta            — Key/value metadata table
├── gateway_routing       — Gateway routing metadata
├── compression_locks     — Cross-process compression locking
├── async_delegations     — Async delegation bookkeeping
├── delivery_obligations  — Gateway outbox (owed replies); created lazily by gateway/delivery_ledger.py
├── runtime_epoch         — Session authority's owner epoch + instance id (one row)
├── session_admissions    — Durable per-session input FIFO (queued → started → terminal; unknown on owner loss)
├── worker_executions     — Managed worker/child/cron/kanban executions bound to a session and epoch
├── worker_receipts       — Ordered, digest-checked results a managed worker reported
└── schema_version        — Single-row table tracking migration state
```

`session_admissions`, `worker_executions` and `worker_receipts` reference `sessions`
with `ON DELETE RESTRICT`: deleting or pruning a session retires its terminal ledger
rows in the same transaction and refuses while work is live or `unknown`. An input that
was `started` when its owner died becomes `unknown` at the next owner start and is never
replayed; its later inputs wait until it is resolved (`prompt.resolve_unknown`).

The `runtime_epoch` row is the store's owner fence: the gateway captures it once at boot
and every write is checked against it, so bumping it is a takeover. Only the agent's lock
holder may take it over — `begin_runtime_epoch()` refuses a bump while another process
holds the agent's `gateway.lock` flock, because a stray bump leaves the running gateway
permanently behind the fence: every write on that store then fails with `stale_epoch` until
it restarts, and `/reset` does not recover it (#142330).

The takeover is also where a build adopts the store's saved state, so the same write first
checks that this build can read it (`persistence/sqlite/authority/state_compat.py`, rules in
`session_rules/state_compat.py`). A build cannot probe for saved state it does not know, so
a feature whose saved state an older build cannot interpret must declare it: it writes the
`state_meta` marker `state_compat.feature.v1.<name>` in the transaction that stores that
state, deletes it once the state drains, and adds `<name>` to `STATE_FEATURES`. The takeover
refuses with `IncompatibleSavedState` (`incompatible_saved_state`) when a marker names a
feature outside this build's `STATE_FEATURES`, or when the `state_compat.writer.v1` stamp (the
release that last took the store over) does not parse. The takeover's write rolls back with
the epoch and the store as they were, before any recovery or dispatch, and the refusal names
the blocking features or the unreadable stamp. A refused launch profile fails the boot; a
refused served secondary is parked and the gateway serves the others. (The schema setup every
writable open runs comes before the takeover and is not gated by the check.) A store this
build can read is taken over and stamped with this build in `state_compat.writer.v1`. Only a
build that has this check reads the markers, so they guard no move to a release older than this check.

`hermes sessions recover` copies the row-bearing tables above into the
recovered database (FTS indexes and `schema_version` are regenerated), including
the lazily-created `delivery_obligations` ledger when the source has one — its
row count is verified like `sessions`/`messages`. The four runtime-ledger tables
(`runtime_epoch`, `session_admissions`, `worker_executions`, `worker_receipts`) are
inventoried and reported as excluded, not copied: a partial ledger could replay
started effects or adopt another owner's workers. A full `hermes backup` restore keeps
the complete ledger for startup reconciliation instead.

Key design decisions:
- **WAL mode** for concurrent readers + one writer (gateway multi-platform)
- **FTS5 virtual table** for fast text search across all session messages
- **Session lineage** via `parent_session_id` chains (compression-triggered splits)
- **Source tagging** (`cli`, `telegram`, `discord`, etc.) for platform filtering
- Batch runner and RL trajectories are NOT stored here (separate systems)


## SQLite Schema

### Sessions Table

Abridged — see `SCHEMA_SQL` in `persistence/sqlite/_schema_ddl.py` (applied by `persistence/sqlite/_schema.py`) for the full current column list
(which also includes gateway routing metadata such as `session_key`, `chat_id`,
`chat_type`, `thread_id`, `display_name`, `origin_json`, `expiry_finalized`,
workspace fields `cwd` / `git_branch` / `git_repo_root`, handoff and
compression-failure fields, `profile_name`, `transport_profile` (the multiplex
bot that received the lane, nullable), `rewind_count`, `archived`,
`auto_archived` (set only by the idle sweep; a resume or compression
continuation clears a sweep-only archive, never a deliberate one), and
`pinned`):

```sql
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    user_id TEXT,
    model TEXT,
    model_config TEXT,
    system_prompt TEXT,
    parent_session_id TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    end_reason TEXT,
    message_count INTEGER DEFAULT 0,
    tool_call_count INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cache_read_tokens INTEGER DEFAULT 0,
    cache_write_tokens INTEGER DEFAULT 0,
    reasoning_tokens INTEGER DEFAULT 0,
    billing_provider TEXT,
    billing_base_url TEXT,
    billing_mode TEXT,
    estimated_cost_usd REAL,
    actual_cost_usd REAL,
    cost_status TEXT,
    cost_source TEXT,
    pricing_version TEXT,
    title TEXT,
    api_call_count INTEGER DEFAULT 0,
    -- ... additional gateway/workspace/handoff/compression columns ...
    prompt_cache_clock TEXT,  -- JSON of the latest prompt-cache event (agent/prompt_cache_clock.py)
    FOREIGN KEY (parent_session_id) REFERENCES sessions(id)
);

CREATE INDEX IF NOT EXISTS idx_sessions_source ON sessions(source);
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions(parent_session_id);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_title_unique
    ON sessions(title) WHERE title IS NOT NULL;
```

`prompt_cache_clock` is nullable JSON: the route (provider, normalized base URL, model), requested
and granted cache tiers, one coverage deadline per tier, the guaranteed and estimated ends,
confidence, send time, and the session's context generation when the last request read or wrote
the provider's prompt cache. It rides the same queued token-count batch as the usage counters (no
extra write on the turn loop). The context generation is the number of rows a compaction or prune
archived (`active = 0, compacted = 1`): it only grows, so a saved clock recorded before an in-place
compaction no longer validates after a restart; for a managed worker the owner stamps that count
onto the clock inside the usage receipt that carries it. A resumed agent restores the clock before its first
response is recorded, and the agentless `session.context_breakdown` reads it too, checked against
the row's persisted model and `model_config` provider/base URL so a `/model` switch reports
`unknown`. Every clock read is advisory: a failed store read reports `unknown` and never fails the
turn. Sessions stored
before the column fall back to the newest assistant row's timestamp (`assumed`, never guaranteed).

`user_id` is the principal on the other end of the session: messaging adapters
store the platform sender id, and `desktop` / dashboard sessions opened through
an authenticated `hermes serve` (OAuth or the basic username/password provider)
store the login as `<provider>:<user id>` (for example `basic:alice`). Sessions
with nobody behind them — anonymous loopback use, `subagent`, `cron`, `kanban`
— keep it empty. The value is set when the row is created and never inferred
later.

### Messages Table

Abridged — the full schema also includes `effect_disposition`,
`platform_message_id`, `observed`, `active`, `compacted`, `api_content`,
`display_kind`, `display_metadata`, `message_uid`, `absorbed_message_uids`,
`tool_call_uids`, and `tool_call_uid`:

```sql
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT,
    tool_call_id TEXT,
    tool_calls TEXT,
    tool_name TEXT,
    timestamp REAL NOT NULL,
    token_count INTEGER,
    finish_reason TEXT,
    reasoning TEXT,
    reasoning_content TEXT,
    reasoning_details TEXT,
    codex_reasoning_items TEXT,
    codex_message_items TEXT
    -- ... additional display/compaction columns ...
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id);
```

Notes:
- `tool_calls` is stored as a JSON string (serialized list of tool call objects)
- `reasoning_details`, `codex_reasoning_items`, and `codex_message_items` are stored as JSON strings
- `reasoning`, `reasoning_content` and `reasoning_details` are always kept in history. On the chat-completions wire every assistant turn replays its stored reasoning on the carriers the route reads (`agent/message_sanitization.py::route_reasoning_carriers`): `reasoning_content` everywhere by default; plus `reasoning` and `reasoning_details` on OpenRouter-format gateways (OpenRouter, Kilo, Vercel AI Gateway, Nous Portal); `reasoning_details` on Novita, MiniMax `/v1` and TokenHub; `reasoning` on local servers, Ollama and Upstage. Strict schemas (Mistral, Groq, Cerebras, SambaNova) get no reasoning key, and Fireworks gets `reasoning_content` only. Only DeepSeek, Kimi and MiMo pad a reasoning-less tool-call turn with `" "`. When a route rejects a field by name ("Extra inputs are not permitted, field: messages[N].reasoning_details"), Hermes records it for that provider/host/model, strips it and retries once. The record lasts for the session and never touches history.
- Desktop history hydration retains assistant sidecars in both REST and JSON-RPC (`session.resume`, `session.activate`, `session.history`) projections, including rows with reasoning and tool calls. REST may return the SQLite JSON string while RPC returns decoded items; Desktop accepts both. A final Responses reply may live only in `codex_message_items` while `content` is empty. Canonical content still takes precedence, and analysis/commentary items are not promoted to reply text.
- `reasoning` stores the raw reasoning text for providers that expose it
- A reasoning-only clean stop (empty `content`, `finish_reason=stop`, reasoning present) is answered with the reasoning text, but the assistant row is never written with that text as `content`: `content` stays empty, the text lives in `reasoning`/`reasoning_content`, and `api_content` carries it so the next request replays the answer byte-identically. History surfaces therefore show it as reasoning, not as a reply.
- `api_content` is a byte-fidelity sidecar: the exact content string sent to the API for this message when it differs from `content` (ephemeral memory/plugin injections, persist overrides). It preserves the wire bytes for prompt-cache-stable replay — stored as sent, except lone surrogates, which sqlite3 cannot bind and which the conversation loop scrubs from every outgoing payload anyway. `NULL` means `content` was sent verbatim.
- Timestamps are Unix epoch floats (`time.time()`)
- `message_uid` is the durable per-message id (32 hex, `uuid4().hex`): minted once at a row's first insert and copied by every clone (in-place compaction generations, rotation children, concurrent-tail clones, `replace_messages` re-issues, export/import), so one logical message keeps one uid while its physical `id` changes. Row-addressed rewrites leave it alone. It is restored on every projection (`get_messages_as_conversation` sets it unconditionally; `_row_id` stays opt-in) and stripped from provider requests. Context engines key their own per-message state on it — see [Context Engine Plugins](./context-engine-plugin.md#stable-message-identity-message_uid).
- `absorbed_message_uids` is the merge witness: a JSON list of the `message_uid`s the host folded into this row (alternation repair's user and assistant merges, the compressor's in-flight restatement and anchor folds; the composite keeps the first constituent's uid). Written when the survivor is flushed, rewritten with it, restored as the live `_absorbed_message_uids`, `NULL` on rows that absorbed nothing.
- `tool_call_uids` (assistant rows) is a JSON `{tool_call_id: uid}` map giving each entry of `tool_calls` a per-occurrence id, because provider tool-call ids repeat (calls repeating an id inside one response share its uid; after two assistant turns are folded, an id both name maps to a list of uids, one per occurrence in call order); `tool_call_uid` (tool rows) is the matching value for the result. The `tool_calls` JSON itself is never modified. Minted at the assistant row's first insert, paired onto the result at flush or, when the column is `NULL`, derived on restore from the preceding assistant row; restored as the live `_tool_call_uids` / `_tool_call_uid`.

### Other tables

The listings above cover the tables most consumers query. `SCHEMA_SQL` also
declares `schema_version`, `system_prompts`, `session_model_usage`,
`runtime_epoch`, `session_admissions`, `worker_executions`, `worker_receipts`,
`state_meta`, `sessions_change_journal`, `gateway_routing`,
`gateway_hygiene_state`, `conversation_generations`, `gateway_heartbeats`,
`compression_locks`, `session_turn_leases`, `async_delegations` and
`resumable_subagents`, plus the `messages_fts` and `messages_fts_trigram`
virtual tables described below.

### FTS5 Full-Text Search

```sql
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    tool_name,
    tool_calls,
    content='messages',
    content_rowid='id'
);
```

The FTS5 table is kept in sync via three triggers that fire on INSERT, UPDATE,
and DELETE of the `messages` table. The current triggers are gated on the
`fts_rebuild_high_water` / `fts_rebuild_progress` markers in `state_meta` (so a
background FTS rebuild can proceed without double-indexing) and cover all three
indexed columns — see `SCHEMA_SQL` in `persistence/sqlite/_schema_ddl.py` for the exact SQL.


## Dashboard browsing and owner maintenance

Session browsing opens `state.db` read-only. GET listing, search, details,
messages, statistics and export never create an absent database, quarantine a
zero-byte file, reconcile a stale schema, or trigger auto-archive. Uninitialized
or incompatible stores return HTTP 503 with owner-start/recovery guidance;
agent aggregation reports schema failures in its per-agent `errors` list.

The agent's gateway initializes and reconciles its store at startup. The
standalone `serve` backend retains its existing startup reconciliation worker.
Configured `sessions.auto_archive` remains active through gateway startup and
housekeeping, or the standalone backend's maintenance ticker, independently of
browsing. Explicit mutation endpoints retain their existing write behavior.

SQLite WAL readers still participate in shared-memory coordination: `mode=ro`
may create empty WAL/SHM sidecars or update SHM read marks. The read-only contract
forbids canonical schema/data writes, repair and checkpointing; it does not make
live SQLite coordination files immutable.

## Making storage changes [#making-storage-changes]

Code outside `persistence/` and `persistence_assembly.py` reaches `state.db` only through the storage interface. Three rules keep it that way:

1. Need data the interface does not expose: add a verb to the interface with a contract test, and implement it in the backend. Never open the file directly.
2. Tables and triggers belong to the backend. Every store gets them through the upgrade step, not whenever something opens the file.
3. Before merging a schema change, open a previous-release store with the new code, read-only as well as read-write.

`scripts/ci/check_backend_imports.py` enforces the first rule in CI and in `scripts/check`. A function outside the storage layer fails it when it opens a SQLite connection and names `state.db` (`state-db-connect`); when it runs SQL on a `state.db` table on a connection not known to target another database (`state-db-sql`: a passed-in connection counts, one opened on `kanban.db` does not); or when it reads `sqlite_master` in a file that names `state.db` (`state-db-schema-read`). Each failure names the file, the line and the rule. Tests, eval harnesses under `evals/` and rig harnesses under `scripts/desktop_rig/` are not checked, because they inspect a store from outside on purpose.

The guard reads table names from the backend's `CREATE TABLE` statements, plus `_RUNTIME_TABLES` in the guard for tables whose name is built at run time. When `tests/scripts/test_check_backend_imports.py` reports a table a fresh store creates that the scan misses, add that name to `_RUNTIME_TABLES`.

Files that keep such access until they move onto the storage interface are listed in `scripts/ci/state_db_access_allowlist.tsv`, one `path<TAB>reason` line each. A listed file that no longer reaches `state.db` fails the check until its line is removed.

When the guard flags code that does not touch `state.db`, name the other database where the connection opens: a literal path such as `kanban.db`, or a path helper named for that database, such as `kanban_db_path()`. `gateway.hosted_rooms.default_db_path()` does not count: it returns `shared-state.db`, which the storage layer owns. When the code does read `state.db` and the interface has no verb for it, add the verb. An allowlist line is the exception, and adding one needs a review from a persistence owner.

## Schema Version and Migrations

Current schema version: **35**

The `schema_version` table stores a single integer. Simple column additions are handled declaratively by `_reconcile_columns()` (which diffs live columns against `SCHEMA_SQL` and ADDs any missing ones). The version-gated chain is reserved for data migrations and index/FTS changes that can't be expressed declaratively:

| Version | Change |
|---------|--------|
| 1 | Initial schema (sessions, messages, FTS5) |
| 2 | Add `finish_reason` column to messages |
| 3 | Add `title` column to sessions |
| 4 | Add unique index on `title` (NULLs allowed, non-NULL must be unique) |
| 5 | Add billing columns: `cache_read_tokens`, `cache_write_tokens`, `reasoning_tokens`, `billing_provider`, `billing_base_url`, `billing_mode`, `estimated_cost_usd`, `actual_cost_usd`, `cost_status`, `cost_source`, `pricing_version` |
| 6 | Add reasoning columns to messages: `reasoning`, `reasoning_details`, `codex_reasoning_items` |
| 7 | Add `reasoning_content` column to messages |
| 8 | Add `api_call_count` column to sessions |
| 9 | Add `codex_message_items` column to messages for Codex Responses message id/phase replay |
| 10 | Add `messages_fts_trigram` virtual table (trigram tokenizer for CJK / substring search) and backfill existing rows |
| 11 | Re-index `messages_fts` and `messages_fts_trigram` to cover `tool_name` + `tool_calls` and switch from external-content to inline mode; drop old triggers and backfill every message row |
| 16 | Tag delegate subagent rows in `model_config` (`$._delegate_from`) so session pickers stay clean after parent deletes orphan them |
| 18 | Gateway metadata consolidation — backfill `display_name` / `origin_json` / `expiry_finalized` from `sessions.json` |
| 20 | Per-model usage attribution — seed `session_model_usage` rows from historical per-session aggregate totals |
| 22 | Task-dimension usage attribution — rebuild `session_model_usage` so the `task` column participates in the PRIMARY KEY |
| 23 | FTS storage redesign — external-content FTS tables replacing the v11 inline-mode copies (opt-in transition for existing DBs) |
| 25 | De-duplicate system prompt snapshots into the `system_prompts` table (the old inline `sessions.system_prompt` column stays a read fallback) |
| 29 | Cron sessions leave the trigram (substring/CJK) index; `messages_fts_trigram_src` view + triggers filter on `sessions.source`, one-time rebuild purges historical rows |
| 30 | Delegate-child (subagent) sessions leave the trigram index too — `source='subagent'` or the `$._delegate_from` marker (`FTS_TRIGRAM_SESSION_SQL`). Rows stay in `messages` and the standard `messages_fts` word index, so `session_search` still finds them; only the ~2.6× trigram shadow tables shrink. Same one-time rebuild as v29 |
| 31 | `messages.message_uid`, `absorbed_message_uids`, `tool_call_uids`, `tool_call_uid` (declarative column adds), a backfill of a fresh `message_uid` onto every row that predates the column (2,000-id chunks, each its own short write; one open spends about a second past its first chunk and resumes from the `message_uid_backfill_id` meta cursor on the next open, until the `message_uid_backfill` marker ends it, so a large store never holds the write lock for the whole table), and the `messages_message_uid_insert` trigger that mints one for any row inserted without it (an older build writing into the store), so a v31 store hands every row to consumers with an id (tool-call uids are minted when a row is next written; results are paired on restore) |
| 32 | No data migration: records that the store has the tables and columns declared under v31 (already created by `SCHEMA_SQL` + `_reconcile_columns()`) |
| 33 | Re-tag delegate subagent rows (`source='subagent'` with a parent) whose `model_config` lost the `$._delegate_from` marker, so a parent's resume no longer follows the child as a continuation |
| 34 | Mark sessions created as subagents and later handed off with `/handoff` as adopted by the chat (`$._chat_adopted`), so the route guard keeps them instead of evicting them as captures |
| 35 | Restore the `$._delegate_from` marker on child sessions where a continue stamped another owner's session over it, so the child no longer reads as its parent's own continuation |

Versions not listed above were declarative column additions handled by `_reconcile_columns()` (version bump only, no data migration).

The data-migration chain stamps `schema_version` once, at its end, and not at all while FTS5 is unavailable; once stamped, the version-gated backfills (v16/v18/v20/v25/v33) never run again. v16, v20 and v33 skip on a non-lock `OperationalError` and v18 on any non-lock exception, as before. A SQLite lock error from a sibling process holding the write lock propagates instead, so the open's lock-patience loop retries the whole open, up to its deadline, before the stamp. While FTS5 is unavailable the version is never stamped, so a lock error there only skips the backfill for this open (the next open reruns it) and never fails the open. The v25 prompt dedupe still stops on any `OperationalError`, a lock included; rows it did not reach keep the inline `system_prompt` as a read fallback.

Declarative column adds use `ALTER TABLE ADD COLUMN` wrapped in try/except to handle the column-already-exists case (idempotent).


## Write Contention Handling

Several processes still open one `state.db`: the gateway (the canonical session
writer), read-only browsers (dashboard, `hermes sessions list`), maintenance commands,
and writers of non-session tables. The SQLite backend's store holder (`StoreHolder` in
`persistence/sqlite/_holder.py`) handles write contention with:

- **Short SQLite timeout** (1 second) instead of the default 30s
- **Time-budgeted application-level retry** with random jitter (20-150ms for the
  first 2s, then 250ms-1s): 20s for routine writes, 60s for transcript writes
  (their failure aborts the turn), 0.5s for observation-only activity writes
- **BEGIN IMMEDIATE** transactions to surface lock contention at transaction start
- **Periodic WAL checkpoints** every 50 successful writes (PASSIVE mode)

This avoids the "convoy effect" where SQLite's deterministic internal backoff
causes all competing writers to retry at the same intervals.

```
_WRITE_PATIENCE_S, _TRANSCRIPT_WRITE_PATIENCE_S, _ACTIVITY_WRITE_PATIENCE_S = 20.0, 60.0, 0.5
_WRITE_RETRY_MIN_S, _WRITE_RETRY_MAX_S = 0.020, 0.150
_WRITE_RETRY_SLOW_MIN_S, _WRITE_RETRY_SLOW_MAX_S = 0.250, 1.000
_CHECKPOINT_EVERY_N_WRITES = 50
```

When a writer exhausts its budget the turn ends with
`session_persistence_failed:locked` and, on Linux, `persistence/sqlite/_state/lockowners.py`
logs a WARNING naming the process that held the lock at that moment
(`PID 594094 (hermes --worktree --yolo) holds WAL write lock on state.db-shm`),
read from `/proc/locks` — SQLite's byte-range `fcntl` locks encode the lock kind
in their offset (`state.db-shm` byte 120 = WAL write, 121 = checkpoint,
123-127 = read slots; the 1 GiB pending-byte page on `state.db` = rollback-journal
PENDING/RESERVED/SHARED). The open-descriptor scan cannot make this distinction
because every Hermes process has the DB open. Look for that line in
`~/.hermes/logs/errors.log` next to the `database is locked` failure.

Lock contention is recognised by SQLite result code (`SQLITE_BUSY` /
`SQLITE_LOCKED`, `storage_errors.is_sqlite_lock_error`), not by message
text. In rollback-journal (`delete`) mode a lock lost inside FTS5's table
constructor arrives as `SQLITE_BUSY` with the text `vtable constructor failed:
messages_fts`; it is treated like `database is locked`. Opening a writable
store waits up to `_WRITE_PATIENCE_S`; a read-only open waits its
`_READ_BUSY_TIMEOUT_S` (5 s) read budget once. If the lock outlasts that, the dashboard
answers 503 (busy), not 500.


## Common Operations

Application code reaches the store through one entry point, `persistence_assembly`. `open_persistence(scope)` returns a handle bound to one agent's store. The handle carries one repository per capability (`sessions`, `messages`, `lineage`, `search`, `maintenance`, `state_meta`, ...), and no operation takes an agent argument. The contracts and their typed records live in `persistence/`; the SQLite backend in `persistence/sqlite/` implements them. Code on an asyncio event loop uses the awaitable view `store.aio` (`await store.aio.messages.read_transcript(...)`), which runs each call off the loop.

### Initialize

```python
from pathlib import Path
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope

store = open_persistence(profile_scope())          # Default: get_hermes_home() / "state.db"
store = open_persistence(profile_scope("coder"))   # A named profile's store
store = open_persistence(profile_scope(home=Path("~/.hermes/cache/scratch/test-home").expanduser()))  # <home>/state.db
store.close()                                      # Each handle releases its reference once

# Read-only access never creates, migrates or repairs a store
with open_persistence_reader("coder") as reader:
    count = reader.sessions.count_sessions()
```

Handles on one agent share one backend per process. Opening a handle touches no file: the store opens on the handle's first use, or at once with `open_persistence(scope, eager=True)`, so an unopenable store raises its typed error there.

### Let a host choose each activity's store

A program that embeds Hermes and decides which store each activity uses installs a resolver once, before anything names or opens a store:

```python
from persistence import ProfileScope
from persistence_assembly import set_scope_resolver

def resolve(profile=None, *, home=None) -> ProfileScope:
    ...  # raise to refuse: nothing is bound, or this activity may not name a profile or home

set_scope_resolver(resolve)
```

`profile_scope()` then returns the resolver's answer. With no argument, that answer is the one store the current activity may use. Every open, first use and later use of a handle asks again, and so does every use of a repository, awaitable view or admin handle kept from it, and of what a snapshot or repair block yields. If the answer is a different store, the call raises `StoreScopeRefused`. Closing a handle, leaving a block, and `close_all_stores()` never ask. The resolver runs on whichever thread uses the store, so a thread without the activity's context is refused: start it with `hermes_scope.carry`.

An agent without a home folder has the scope `ProfileScope(profile_dir=None, name="default", store_key=key)`. The key is an opaque string that only the host and its storage backend interpret. Such a store has no file: `store_location()` returns `None` and the admin functions return `AdminUnsupported`. Code that needs a folder uses `scope.home`, which raises `StoreScopeRefused` when there is none, and no local file is read instead.

An activity with a home folder uses only its own `state.db`. `open_persistence_reader` and `open_store_admin` accept a file path only when it leads to that store, and then open the store rather than the path. If the store file is or becomes a link to another file, every use raises `StoreScopeRefused`, so a host that moves store files elsewhere must move the home folder, not link `state.db`. `close_stores_under` follows the same rule: it refuses a linked store and closes nothing. Admin verbs that take a file path, such as `backup_to`, `restore_from` and `recover_transcripts`, are refused.

Under a resolver, `open_store_admin(path, provider=...)` ignores `provider`. The path stands for the activity's own store, so the provider in that profile's configuration serves it. Without a resolver, `provider` still wins over the configured one.

`try_acquire_auto_maintenance_lock()` returns a lock that you free with `lock.release()`. The older `admin.release_auto_maintenance_lock(lock)` still works without a resolver, and the automatic prune still uses it on a custom admin that has it. An admin handle opened under a resolver does not have this verb, because a release that depends on the current activity could leave the lock held. Code that runs under a resolver must call `lock.release()`.

Without a resolver, every profile keeps its own `state.db`, as before.

### Serve agents without a home folder from an installed provider

The built-in SQLite backend keeps one file per home folder, so an agent without one needs a storage provider that comes in an installed Python package. The package declares it as an entry point:

```toml
[project.entry-points."hermes_agent.persistence"]
acme-store = "acme_store:open_backend"
```

The host names it in the `config.yaml` of its launch home:

```yaml
persistence:
  provider: acme-store
```

At startup, the host pins that home and then installs its resolver:

```python
from hermes_constants import pin_process_hermes_home
from persistence_assembly import set_scope_resolver

pin_process_hermes_home(launch_home)  # the folder the host was started for, not one an activity supplies
set_scope_resolver(resolve)           # reads persistence.provider from the pinned home, once
```

`set_scope_resolver` is the only moment the name is read. A later change to `HERMES_HOME`, to the pin or to the file has no effect until the host restarts, and neither does a `config.yaml` in a folder that an activity binds. The package itself is imported at the first use of a store.

There is no default, and the launch home that multiplexing keeps for routing does not count as a pin. The host must supply a literal absolute path, without relying on shell expansion. If the host pinned no home, a blank one or a relative path, the file names no provider, or the provider is missing, provided by two packages or fails to load, every use of such a store raises `ValueError` with the reason. A host whose agents all have home folders needs neither the pin nor a provider.

`open_backend(stores, *, read_only, read_patience_s)` returns a `PersistenceBackend`, whose `open(scope)` returns a `PersistenceStore` (both in `persistence/core/backend.py`). `stores` is empty for these agents, and the backend tells them apart by `scope.store_key`. One writable backend serves all of them until `close_all_stores()`. Each `open_persistence_reader` gets a read-only backend of its own, so a package with a connection pool shares it between its backends. The checks described above run before a call reaches the backend, so a backend must verify the caller again inside each transaction.

Two parts of the store interface need care in a remote backend:

- **`ready()`** opens the store at once, and `open_persistence(scope, eager=True)` calls it. It raises a typed error such as `StoreUnavailable` when the store cannot be opened, changes nothing stored and can be called again. A store without it is refused at its first use.
- **`health`** answers `storage_health()` and `store_exists()`. Callers take "no store yet" to mean there is nothing to read, so `initialized()` raises `StoreUnavailable` when the database is out of reach instead of returning `False`. A backend without health checks raises `CapabilityUnsupported`.

Two functions describe `state.db` only. For an agent without a home folder, `store_schema_version()` returns `None` and `transcript_write_patience_s()` raises `CapabilityUnsupported`.

Profiles with a home folder keep using the built-in backend. Naming an installed provider in such a profile raises `ValueError`.

### Create and Manage Sessions

```python
from persistence.conversation.sessions import NewSession

# Create a new session
store.sessions.create(NewSession(
    session_id="sess_abc123",
    source="cli",
    model="anthropic/claude-sonnet-4.6",
    user_id="user_1",
    parent_session_id=None,  # or previous session ID for lineage
))

# End a session
store.sessions.end("sess_abc123", "user_exit")

# Reopen a session (clear ended_at/end_reason)
store.sessions.reopen("sess_abc123")
```

### Store Messages

```python
from persistence.conversation.messages import NewMessage

msg_id = store.messages.append("sess_abc123", NewMessage(
    role="assistant",
    content="Here's the answer...",
    tool_calls=({"id": "call_1", "function": {"name": "terminal", "arguments": "{}"}},),
    token_count=150,
    finish_reason="stop",
    reasoning="Let me think about this...",
))
```

### Retrieve Messages

```python
# Stored rows with all metadata (TranscriptRow records; as_wire_row() gives the dict)
rows = store.messages.read_transcript("sess_abc123")

# OpenAI conversation format (for API replay)
conversation = [m.as_openai_message() for m in store.messages.read_conversation("sess_abc123")]
# Returns: [{"role": "user", "content": "..."}, {"role": "assistant", ...}]
```

`TranscriptRead` and `ConversationRequest` (same module) choose the view (active, display or all rows), the page, and whether to read the compression lineage root to tip.

### Session Titles

```python
# Set a title (must be unique among non-NULL titles; TitleConflict otherwise)
store.sessions.set_title("sess_abc123", "Fix Docker Build")

# Resolve by title (returns most recent in lineage)
session_id = store.sessions.resolve_by_title("Fix Docker Build")

# Auto-generate next title in lineage
next_title = store.sessions.next_title_in_lineage("Fix Docker Build")
# Returns: "Fix Docker Build #2"
```


## Full-Text Search

The `search` repository's `search_messages()` supports FTS5 query syntax with automatic sanitization of user input.

### Basic Search

```python
hits = store.search.search_messages("docker deployment")
```

### FTS5 Query Syntax

| Syntax | Example | Meaning |
|--------|---------|---------|
| Keywords | `docker deployment` | Both terms (implicit AND) |
| Quoted phrase | `"exact phrase"` | Exact phrase match |
| Boolean OR | `docker OR kubernetes` | Either term |
| Boolean NOT | `python NOT java` | Exclude term |
| Prefix | `deploy*` | Prefix match |

### Filtered Search

```python
# Search only CLI sessions
hits = store.search.search_messages("error", source_filter=["cli"])

# Exclude gateway sessions
hits = store.search.search_messages("bug", exclude_sources=["telegram", "discord"])

# Search only user messages
hits = store.search.search_messages("help", role_filter=["user"])
```

### Search Results Format

Each hit is a `SearchHit` record (`persistence/conversation/search.py`) with:
- `message_id`, `session_id`, `role`, `timestamp`, `tool_name`
- `snippet`: FTS5-generated snippet with `>>>match<<<` markers
- `context`: the message before the match, the match itself and the message after, as `SearchContext` records (content truncated to 200 chars)
- `source`, `model`, `session_started`: from the parent session

The SQLite backend's `_sanitize_fts5_query()` (`persistence/sqlite/conversation/_store/search.py`) handles edge cases:
- Strips unmatched quotes and special characters
- Wraps hyphenated terms in quotes (`chat-send` → `"chat-send"`)
- Removes dangling boolean operators (`hello AND` → `hello`)


## Session Lineage

Sessions can form chains via `parent_session_id`. This happens when context
compression triggers a session split in the gateway.

### Query: Find Session Lineage

```sql
-- Find all ancestors of a session
WITH RECURSIVE lineage AS (
    SELECT * FROM sessions WHERE id = ?
    UNION ALL
    SELECT s.* FROM sessions s
    JOIN lineage l ON s.id = l.parent_session_id
)
SELECT id, title, started_at, parent_session_id FROM lineage;

-- Find all descendants of a session
WITH RECURSIVE descendants AS (
    SELECT * FROM sessions WHERE id = ?
    UNION ALL
    SELECT s.* FROM sessions s
    JOIN descendants d ON s.parent_session_id = d.id
)
SELECT id, title, started_at FROM descendants;
```

### Query: Recent Sessions with Preview

```sql
SELECT s.*,
    COALESCE(
        (SELECT SUBSTR(m.content, 1, 63)
         FROM messages m
         WHERE m.session_id = s.id AND m.role = 'user' AND m.content IS NOT NULL
         ORDER BY m.timestamp, m.id LIMIT 1),
        ''
    ) AS preview,
    COALESCE(
        (SELECT MAX(m2.timestamp) FROM messages m2 WHERE m2.session_id = s.id),
        s.started_at
    ) AS last_active
FROM sessions s
ORDER BY s.started_at DESC
LIMIT 20;
```

### Query: Token Usage Statistics

```sql
-- Total tokens by model
SELECT model,
       COUNT(*) as session_count,
       SUM(input_tokens) as total_input,
       SUM(output_tokens) as total_output,
       SUM(estimated_cost_usd) as total_cost
FROM sessions
WHERE model IS NOT NULL
GROUP BY model
ORDER BY total_cost DESC;

-- Sessions with highest token usage
SELECT id, title, model, input_tokens + output_tokens AS total_tokens,
       estimated_cost_usd
FROM sessions
ORDER BY total_tokens DESC
LIMIT 10;
```


## Export and Cleanup

```python
from hermes_constants import get_hermes_dir
from persistence.conversation.messages import ReplaceMode

# The profile's retained native inputs, removed with the sessions that hold them.
media_root = str((get_hermes_dir("cache/documents", "document_cache") / "native-inputs").resolve())

# Export a single session with messages (SessionExport: .session row, .messages)
export = store.maintenance.export_session("sess_abc123")

# Export all sessions (with messages)
all_exports = store.maintenance.export_all(source="cli")

# Delete old sessions (only ended sessions); returns PruneResult(count, deleted_ids)
result = store.maintenance.prune_sessions(older_than_days=90, media_root=media_root)
result = store.maintenance.prune_sessions(older_than_days=30, source="telegram", media_root=media_root)

# Clear messages but keep the session record
store.messages.replace_transcript("sess_abc123", [], ReplaceMode.DESTRUCTIVE)

# Delete session and all messages; returns the removed ids
store.sessions.delete("sess_abc123", media_root=media_root)
```


## Database Location

Default path: `get_hermes_home() / "state.db"` — `~/.hermes/state.db` for the
default agent, `~/.hermes/profiles/<name>/state.db` for a named agent, or
wherever `HERMES_HOME` points (see [Hermes home and agent isolation](#hermes-home-and-profile-isolation)).

The database file, WAL file (`state.db-wal`), and shared-memory file
(`state.db-shm`) are all created in the same directory.
