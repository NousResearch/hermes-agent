"""sqlite-v2 state.db: the record plus every fence its transactions check.
The turn's path writes log entries, parts, usage rows and fences only; nothing derived is kept here, and the hot
tables (messages, parts, usage) carry no covering index beyond the ones listed.
The file stamp (application_id 'HST1', user_version ``_ddl.SCHEMA_VERSION``) and the file pragmas are applied by _ddl.initialize.
"""

import json
import math
import re
from collections.abc import Mapping
from typing import Optional

from .._ddl import SCHEMA_VERSION

SQL = """\
-- ---------- store identity and bookkeeping (a turn's ordinal is the store-wide admission_seq) ----------
CREATE TABLE store (
    singleton            INTEGER PRIMARY KEY CHECK (singleton = 1),
    store_id             TEXT    NOT NULL,
    created_at           REAL    NOT NULL,
    file_generation      TEXT    NOT NULL,
    prompt_refresh_epoch INTEGER NOT NULL DEFAULT 0,
    -- The highest admission sequence ever allocated, store-wide; never lowered, so a deleted or vacuumed turn never
    -- lets a later admission reuse its sequence (``set_at_admission_boundary`` stores it).
    admission_seq        INTEGER NOT NULL DEFAULT 0 CHECK (admission_seq >= 0)
) STRICT;
-- The store schema version, ``_ddl.SCHEMA_VERSION``: the number ``persistence_assembly.store_schema_version()``
-- answers for a sqlite-v2 home and the admin's path-targeted introspection reads (``schema_version_of``).
CREATE TABLE schema_version (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    version   INTEGER NOT NULL
) STRICT;
""" + f"INSERT INTO schema_version (singleton, version) VALUES (1, {SCHEMA_VERSION});\n" + """\
-- An older Hermes' DDL passes over schema_version (CREATE TABLE IF NOT EXISTS) and fails on this name, its first
-- creating statement, before it writes.
CREATE INDEX system_prompts ON store(singleton);

CREATE TABLE migrations (
    name       TEXT PRIMARY KEY,
    applied_at REAL NOT NULL
) STRICT, WITHOUT ROWID;

CREATE TABLE epochs (
    epoch       INTEGER PRIMARY KEY CHECK (epoch > 0),
    instance_id TEXT    NOT NULL,
    started_at  REAL    NOT NULL
) STRICT;
-- The hosted-room epoch fence over the epoch history.
CREATE VIEW runtime_epoch AS
SELECT 1 AS singleton, epoch FROM epochs WHERE epoch = (SELECT MAX(epoch) FROM epochs);

-- ---------- who ----------
CREATE TABLE principals (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL CHECK (kind IN ('person','service','device','system')),
    display_name TEXT,
    created_at   REAL NOT NULL
) STRICT, WITHOUT ROWID;

-- ---------- the session and its edges ----------
CREATE TABLE sessions (
    id                 TEXT PRIMARY KEY,
    owner_principal_id TEXT NOT NULL REFERENCES principals(id),
    created_via        TEXT NOT NULL,
    created_at         REAL NOT NULL,
    ended_at           REAL,
    end_reason         TEXT,
    title              TEXT,
    title_source       TEXT CHECK (title_source IN ('user','auto','derived'))
) STRICT, WITHOUT ROWID;
CREATE UNIQUE INDEX sessions_title ON sessions(title) WHERE title IS NOT NULL;
CREATE INDEX sessions_owner ON sessions(owner_principal_id, created_at DESC);
CREATE INDEX sessions_created ON sessions(created_at);
CREATE INDEX sessions_open ON sessions(created_at) WHERE ended_at IS NULL;

-- At most one inbound edge per session; 'continuation' is the markerless parent edge.
CREATE TABLE links (
    session_id      TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    kind            TEXT NOT NULL CHECK (kind IN ('branch','delegation','reset','continuation')),
    from_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    from_seq        INTEGER,
    created_at      REAL NOT NULL,
    CHECK (from_seq IS NULL OR from_seq >= 1)
) STRICT, WITHOUT ROWID;
-- (created_at, session_id) orders a session's children, so the oldest-continuation-child lookup walks the index.
CREATE INDEX links_from ON links(from_session_id, kind, created_at, session_id);

-- A session's origin and peer identity.
CREATE TABLE session_origins (
    session_id        TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    source            TEXT NOT NULL,
    created_source    TEXT,
    session_key       TEXT,
    user_id           TEXT,
    chat_id           TEXT,
    chat_type         TEXT,
    thread_id         TEXT,
    display_name      TEXT,
    transport_profile TEXT,
    profile_name      TEXT,
    origin_text       TEXT CHECK (origin_text IS NULL OR json_valid(origin_text)),
    updated_at        REAL NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX session_origins_key ON session_origins(session_key) WHERE session_key IS NOT NULL;
CREATE INDEX session_origins_chat ON session_origins(source COLLATE NOCASE, chat_id) WHERE chat_id IS NOT NULL;
CREATE INDEX session_origins_source ON session_origins(source, session_id);
-- The rows sessions.backfill_owners has left to fill: its predicate verbatim, so its probe and its UPDATE walk only
-- these (a backfilled store holds none).
CREATE INDEX sc4_origins_unowned ON session_origins(profile_name) WHERE profile_name IS NULL OR trim(profile_name) = '';

-- Per-person view state keyed (session_id, principal_id): the read marker is a time; the project id lives here only.
CREATE TABLE session_views (
    principal_id  TEXT NOT NULL REFERENCES principals(id),
    session_id    TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    pinned        INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0,1)),
    archived      TEXT CHECK (archived IN ('user','auto')),
    hidden        INTEGER NOT NULL DEFAULT 0 CHECK (hidden IN (0,1)),
    last_read_at  REAL,
    project_id    TEXT,
    updated_at    REAL NOT NULL,
    PRIMARY KEY (session_id, principal_id)
) STRICT, WITHOUT ROWID;

-- Clients attached to a session.
CREATE TABLE subscriptions (
    id                TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    principal_id      TEXT REFERENCES principals(id),
    client_kind       TEXT NOT NULL,
    route_scope       TEXT NOT NULL DEFAULT '',
    platform          TEXT,
    chat_type         TEXT,
    chat_id           TEXT,
    thread_id         TEXT,
    peer_id           TEXT,
    client_key        TEXT,
    user_id           TEXT,
    display_name      TEXT,
    transport_profile TEXT,
    platform_json     TEXT CHECK (platform_json IS NULL OR json_valid(platform_json)),
    settings_json     TEXT CHECK (settings_json IS NULL OR json_valid(settings_json)),
    created_at        REAL NOT NULL,
    activated_at      REAL,
    ended_at          REAL,
    end_reason        TEXT,
    CHECK ((platform IS NULL) = (client_key IS NOT NULL)),
    CHECK (platform IS NULL OR chat_type IS NOT NULL)
) STRICT, WITHOUT ROWID;
CREATE UNIQUE INDEX subscriptions_live_chat ON subscriptions(route_scope, platform, chat_type,
    COALESCE(chat_id, ''), COALESCE(thread_id, ''), COALESCE(peer_id, ''))
    WHERE ended_at IS NULL AND platform IS NOT NULL;
CREATE UNIQUE INDEX subscriptions_live_client ON subscriptions(client_kind, client_key)
    WHERE ended_at IS NULL AND client_key IS NOT NULL;
CREATE UNIQUE INDEX subscriptions_one_active ON subscriptions(session_id)
    WHERE activated_at IS NOT NULL AND ended_at IS NULL;
CREATE INDEX subscriptions_session ON subscriptions(session_id) WHERE ended_at IS NULL;
CREATE INDEX subscriptions_session_all ON subscriptions(session_id);

-- Prefixes whose parts may be unset (NULL = unset, '' = set empty). The key is the sha256 of all seven facets; the
-- prompt and the tools text are held once each in their body tables, named here by the sha256 of the text (NULL for
-- an unset text). Provider writes insert the body before the prefix that names it, in the same transaction; the two
-- foreign keys refuse a new prefix row naming a body the store lacks (salvage and the migration copy with foreign keys
-- off and check after). No child-side index: nothing deletes a body row or changes its key.
CREATE TABLE prefixes (
    sha256               TEXT PRIMARY KEY CHECK (length(sha256) = 64),
    system_prompt_sha256 TEXT REFERENCES prefix_prompts(sha256)
                              CHECK (system_prompt_sha256 IS NULL OR length(system_prompt_sha256) = 64),
    tools_sha256         TEXT REFERENCES prefix_tools(sha256)
                              CHECK (tools_sha256 IS NULL OR length(tools_sha256) = 64),
    model                TEXT,
    model_config_json    TEXT CHECK (model_config_json IS NULL OR json_valid(model_config_json)),
    cwd                  TEXT,
    git_repo_root        TEXT,
    git_branch           TEXT,
    created_at           REAL NOT NULL
) STRICT;
CREATE INDEX p1_prefixes_narrow ON prefixes(sha256, model, model_config_json, cwd);
CREATE TABLE prefix_prompts (
    sha256        TEXT PRIMARY KEY CHECK (length(sha256) = 64),
    system_prompt TEXT NOT NULL
) STRICT;
CREATE TABLE prefix_tools (
    sha256     TEXT PRIMARY KEY CHECK (length(sha256) = 64),
    tools_json TEXT NOT NULL CHECK (json_valid(tools_json))
) STRICT;

-- ---------- turns: the queue and its ledger, the settled result inline ----------
-- A rowid table keyed by its declared primary key, the two large columns last; an unordered read follows rowid order.
CREATE TABLE turns (
    id                     TEXT PRIMARY KEY NOT NULL,
    session_id             TEXT    NOT NULL REFERENCES sessions(id) ON DELETE RESTRICT,
    ordinal                INTEGER NOT NULL CHECK (ordinal >= 1),
    principal_id           TEXT    NOT NULL,
    request_id             TEXT    NOT NULL,
    intent                 TEXT    NOT NULL CHECK (intent IN ('queue','steer','redirect')),
    status                 TEXT    NOT NULL CHECK (status IN ('queued','started','unknown','terminal')),
    outcome                TEXT,
    payload_digest         TEXT    NOT NULL,
    owner_epoch            INTEGER,
    generation             INTEGER,
    result_sha256          TEXT,
    admitted_at            REAL    NOT NULL,
    settled_at             REAL,
    -- The store-wide ``messages.id`` high-water the claim snapshotted when the turn became ``started``: every entry
    -- the turn writes is above it (a branch during the turn stops strictly before its first row). NULL when queued.
    transcript_mark        INTEGER,
    -- Epoch seconds of the claim that made the turn ``started``, kept when it settles; NULL while queued and for a turn
    -- claimed before the store recorded it.
    started_at             REAL,
    p_platform             ANY,
    p_no_automation        ANY,
    p_api_media_type       ANY,
    p_api_history_type     ANY,
    p_att_media_type       ANY,
    p_native_media_type    ANY,
    payload_json           TEXT    NOT NULL CHECK (json_valid(payload_json)),
    result_text            TEXT,
    UNIQUE (principal_id, session_id, request_id),
    UNIQUE (session_id, ordinal),
    CHECK (status != 'started' OR (owner_epoch IS NOT NULL AND generation IS NOT NULL)),
    CHECK ((status = 'terminal') = (settled_at IS NOT NULL))
) STRICT;
CREATE INDEX p1_turns_live_cover ON turns(session_id, ordinal, status, intent, principal_id, request_id, outcome)
    WHERE status != 'terminal';
CREATE INDEX turns_principal_request ON turns(request_id, principal_id);
CREATE INDEX turns_webhook_chat ON turns(json_extract(payload_json, '$.native_text_v1.source.chat_id'))
    WHERE json_extract(payload_json, '$.native_text_v1.source.chat_id') IS NOT NULL;
CREATE INDEX sc3_settled_cover ON turns(settled_at, outcome, result_text IS NOT NULL, status, id)
    WHERE status = 'terminal' AND result_text IS NOT NULL;
CREATE INDEX sc3_steers_narrow ON turns(outcome, owner_epoch) WHERE status = 'terminal' AND outcome = 'steering';
-- The typed columns (p_*, filled by the provider's Python from the payload it writes, ``turn_typed``) and their reads.
CREATE INDEX turns_api_media ON turns(id) WHERE p_api_media_type IS NOT NULL;
CREATE INDEX turns_media_settled ON turns(id)
    WHERE status = 'terminal' AND (p_att_media_type IS NOT NULL OR p_native_media_type IS NOT NULL);

-- ---------- the log: append-only, turn_id optional ----------
CREATE TABLE messages (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT    NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq           INTEGER NOT NULL CHECK (seq >= 1),
    kind          TEXT    NOT NULL CHECK (kind IN ('message','observation','compaction','prune','rewind','prefix','redaction','edit')),
    turn_id       TEXT REFERENCES turns(id),
    role          TEXT CHECK (role IN ('system','user','assistant','tool')),
    created_at    REAL    NOT NULL,
    finish_reason TEXT,
    token_count   INTEGER,
    from_seq      INTEGER,
    to_seq        INTEGER,
    prefix_sha256 TEXT REFERENCES prefixes(sha256),
    prefix_cause  TEXT CHECK (prefix_cause IN ('prompt','tools','model','config','workspace','git','compaction','import')),
    edit_op       TEXT CHECK (edit_op IN ('content','api_content','display','deactivate','prune_rewrite','recount')),
    legacy_uid    TEXT,
    UNIQUE (session_id, seq),
    CHECK ((kind IN ('message','observation','compaction')) = (role IS NOT NULL)),
    CHECK ((kind IN ('compaction','prune','rewind') OR (kind = 'edit' AND edit_op IS NOT 'recount')) = (from_seq IS NOT NULL AND to_seq IS NOT NULL)),
    CHECK (from_seq IS NULL OR (from_seq <= to_seq AND to_seq < seq)),
    CHECK (kind != 'edit' OR from_seq IS NULL OR from_seq = to_seq),
    CHECK ((kind = 'prefix') = (prefix_sha256 IS NOT NULL)),
    CHECK ((kind = 'prefix') = (prefix_cause IS NOT NULL)),
    CHECK ((kind = 'edit') = (edit_op IS NOT NULL))
) STRICT;
CREATE INDEX messages_turn ON messages(turn_id) WHERE turn_id IS NOT NULL;
CREATE INDEX messages_edits ON messages(session_id, kind, seq) WHERE kind != 'message';
CREATE INDEX messages_edits_seq ON messages(session_id, seq) WHERE kind != 'message';
CREATE INDEX messages_edit_target ON messages(session_id, to_seq) WHERE kind = 'edit';
CREATE INDEX messages_legacy_uid ON messages(session_id, legacy_uid) WHERE legacy_uid IS NOT NULL;
CREATE TRIGGER messages_append_only BEFORE UPDATE ON messages
BEGIN SELECT RAISE(ABORT, 'messages are append-only: append a compaction, prune, rewind, edit or redaction entry'); END;

-- Possible tool dispatches: one row per attempt of a call of an assistant request entry, written before the handler
-- starts. Neither presence nor absence proves an outcome.
CREATE TABLE tool_attempts (
    message_id  INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    call_uid    TEXT    NOT NULL,
    attempt_uid TEXT    NOT NULL,
    PRIMARY KEY (message_id, call_uid, attempt_uid)
) STRICT, WITHOUT ROWID;

-- Reactions, appended; the current one is the latest per author.
CREATE TABLE reactions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    session_id TEXT    NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    author     TEXT    NOT NULL,
    emoji      TEXT,
    at         REAL    NOT NULL
) STRICT;
CREATE INDEX reactions_message ON reactions(message_id, author, id);
CREATE INDEX reactions_session ON reactions(session_id, id);
CREATE TRIGGER reactions_append_only BEFORE UPDATE ON reactions
BEGIN SELECT RAISE(ABORT, 'reactions are append-only: append the new reaction'); END;
CREATE TABLE reaction_takes (
    reaction_id INTEGER PRIMARY KEY REFERENCES reactions(id) ON DELETE CASCADE,
    taken_at    REAL    NOT NULL
) STRICT;
CREATE TRIGGER reaction_takes_append_only BEFORE UPDATE ON reaction_takes
BEGIN SELECT RAISE(ABORT, 'reaction_takes are append-only'); END;

-- Typed content of a log entry, in order.
CREATE TABLE parts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id  INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    ordinal     INTEGER NOT NULL CHECK (ordinal >= 0),
    kind        TEXT    NOT NULL CHECK (kind IN ('text','reasoning','tool_call','tool_result','file','provider_item','annotation')),
    format      TEXT    NOT NULL,
    audience    TEXT    NOT NULL DEFAULT 'all' CHECK (audience IN ('all','model','display')),
    call_id     TEXT,
    call_seq    INTEGER,
    tool_name   TEXT,
    effect      TEXT CHECK (effect IN ('none','unknown','committed')),
    body        TEXT,
    blob_sha256 TEXT,
    UNIQUE (message_id, ordinal),
    CHECK (format = 'redacted' OR body IS NOT NULL OR blob_sha256 IS NOT NULL),
    CHECK ((kind IN ('tool_call','tool_result')) = (call_id IS NOT NULL AND call_seq IS NOT NULL)),
    CHECK (effect IS NULL OR kind = 'tool_result')
) STRICT;
CREATE INDEX parts_call_id ON parts(call_id, message_id) WHERE kind = 'tool_call' AND call_id IS NOT NULL;
CREATE INDEX parts_blob ON parts(blob_sha256) WHERE blob_sha256 IS NOT NULL;
-- The one update a part takes is a redaction: format, body and blob_sha256 change, every other column stays.
CREATE TRIGGER parts_redaction_only BEFORE UPDATE ON parts
WHEN NOT (new.format = 'redacted' AND new.body IS NULL AND new.blob_sha256 IS NULL
          AND new.id IS old.id AND new.message_id IS old.message_id AND new.ordinal IS old.ordinal
          AND new.kind IS old.kind AND new.audience IS old.audience AND new.call_id IS old.call_id
          AND new.call_seq IS old.call_seq AND new.tool_name IS old.tool_name AND new.effect IS old.effect)
BEGIN SELECT RAISE(ABORT, 'parts are append-only; the only update is a redaction'); END;

-- ---------- accounting: the usage ledger ----------
CREATE TABLE usage (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         TEXT    NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_id            TEXT REFERENCES turns(id) ON DELETE SET NULL,
    entry              TEXT    NOT NULL DEFAULT 'call' CHECK (entry IN ('call','aux','route','absolute')),
    at                 REAL    NOT NULL,
    model              TEXT,
    billing_provider   TEXT,
    billing_base_url   TEXT,
    billing_mode       TEXT,
    task               TEXT    NOT NULL DEFAULT '',
    api_calls          INTEGER NOT NULL DEFAULT 1 CHECK (api_calls >= 0),
    input_tokens       INTEGER NOT NULL DEFAULT 0,
    output_tokens      INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens  INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens   INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL,
    actual_cost_usd    REAL,
    cost_status        TEXT,
    cost_source        TEXT,
    pricing_version    TEXT,
    CHECK (entry != 'route' OR (api_calls = 0 AND input_tokens = 0 AND output_tokens = 0 AND cache_read_tokens = 0
                                AND cache_write_tokens = 0 AND reasoning_tokens = 0
                                AND estimated_cost_usd IS NULL AND actual_cost_usd IS NULL))
) STRICT;
CREATE INDEX usage_session ON usage(session_id);
CREATE INDEX usage_turn ON usage(turn_id) WHERE turn_id IS NOT NULL;
-- The one update the ledger takes is turn_id's ON DELETE SET NULL action: turn_id cleared, every other column unchanged.
CREATE TRIGGER usage_append_only BEFORE UPDATE ON usage
WHEN NOT (new.turn_id IS NULL AND old.turn_id IS NOT NULL
          AND new.id IS old.id AND new.session_id IS old.session_id AND new.entry IS old.entry AND new.at IS old.at
          AND new.model IS old.model AND new.billing_provider IS old.billing_provider
          AND new.billing_base_url IS old.billing_base_url AND new.billing_mode IS old.billing_mode
          AND new.task IS old.task AND new.api_calls IS old.api_calls AND new.input_tokens IS old.input_tokens
          AND new.output_tokens IS old.output_tokens AND new.cache_read_tokens IS old.cache_read_tokens
          AND new.cache_write_tokens IS old.cache_write_tokens AND new.reasoning_tokens IS old.reasoning_tokens
          AND new.estimated_cost_usd IS old.estimated_cost_usd AND new.actual_cost_usd IS old.actual_cost_usd
          AND new.cost_status IS old.cost_status AND new.cost_source IS old.cost_source
          AND new.pricing_version IS old.pricing_version)
BEGIN SELECT RAISE(ABORT, 'usage is a ledger: append an entry'); END;

-- ---------- fences ----------
CREATE TABLE leases (
    session_id  TEXT    NOT NULL,
    resource    TEXT    NOT NULL CHECK (resource IN ('turn','compaction')),
    holder      TEXT,
    epoch       INTEGER REFERENCES epochs(epoch),
    generation  INTEGER NOT NULL DEFAULT 0,
    revision    INTEGER NOT NULL DEFAULT 0,
    acquired_at REAL,
    expires_at  REAL,
    PRIMARY KEY (session_id, resource),
    CHECK ((holder IS NULL) = (expires_at IS NULL)),
    CHECK (resource = 'turn' OR (generation = 0 AND revision = 0))
) STRICT, WITHOUT ROWID;
CREATE INDEX leases_expires ON leases(expires_at) WHERE expires_at IS NOT NULL;
CREATE TRIGGER sessions_delete_leases BEFORE DELETE ON sessions
BEGIN
    DELETE FROM leases WHERE session_id = old.id;
END;

-- ---------- runs ----------
CREATE TABLE runs (
    id                TEXT PRIMARY KEY,
    kind              TEXT    NOT NULL CHECK (kind IN ('cron','child','compute','kanban')),
    session_id        TEXT REFERENCES sessions(id) ON DELETE RESTRICT,
    origin_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    origin_turn_id    TEXT REFERENCES turns(id) ON DELETE SET NULL,
    status            TEXT    NOT NULL CHECK (status IN ('registered','running','unknown','terminal')),
    owner_epoch       INTEGER NOT NULL REFERENCES epochs(epoch),
    generation        INTEGER NOT NULL,
    adoption_digest   TEXT    NOT NULL,
    last_sequence     INTEGER NOT NULL DEFAULT 0 CHECK (last_sequence >= 0),
    spec_json         TEXT CHECK (spec_json IS NULL OR json_valid(spec_json)),
    result_sha256     TEXT,
    stop_cause        TEXT,
    pinned            INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0,1)),
    created_at        REAL    NOT NULL,
    updated_at        REAL    NOT NULL,
    ended_at          REAL,
    CHECK ((status = 'terminal') = (ended_at IS NOT NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX runs_session_status ON runs(session_id, status);
CREATE INDEX runs_open ON runs(kind, status);
CREATE INDEX runs_origin_turn ON runs(origin_turn_id) WHERE origin_turn_id IS NOT NULL;
CREATE INDEX runs_origin_session ON runs(origin_session_id) WHERE origin_session_id IS NOT NULL;  -- FK action index (SET NULL on session delete)

-- Sequenced run receipts; a result up to the inline threshold is kept inline.
CREATE TABLE run_receipts (
    run_id          TEXT    NOT NULL REFERENCES runs(id) ON DELETE RESTRICT,
    sequence        INTEGER NOT NULL CHECK (sequence > 0),
    payload_digest  TEXT    NOT NULL,
    result_sha256   TEXT,
    result_text     TEXT,
    title_candidate TEXT,
    PRIMARY KEY (run_id, sequence),
    CHECK ((result_text IS NULL) != (result_sha256 IS NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX run_receipts_title ON run_receipts(run_id) WHERE title_candidate IS NOT NULL;

-- ---------- idempotency and retirement ----------
-- receipts: a rowid table like turns, result_json last.
CREATE TABLE receipts (
    key          TEXT PRIMARY KEY NOT NULL,
    kind         TEXT NOT NULL CHECK (kind IN ('mutation','create','bind','turn_tombstone','run_tombstone','retired_session',
                                               'retired_route','replacement','deferred_pick','retired_media',
                                               'history_control','declared_key','retired_spillover')),
    principal_id TEXT,
    session_id   TEXT,
    request_id   TEXT,
    digest       TEXT,
    expiring     INTEGER NOT NULL DEFAULT 0 CHECK (expiring IN (0,1)),
    created_at   REAL NOT NULL,
    r_session_id ANY,
    r_lineage    ANY,
    r_target     ANY,
    r_route      ANY,
    r_operation  ANY,
    r_status     ANY,
    r_revision   ANY,
    r_branched   ANY,
    result_json  TEXT CHECK (result_json IS NULL OR json_valid(result_json)),
    CHECK (expiring = 0 OR kind IN ('retired_session','retired_route'))
) STRICT;
CREATE INDEX receipts_session ON receipts(session_id, kind);
CREATE INDEX receipts_expiring ON receipts(expiring, created_at) WHERE expiring = 1;
CREATE INDEX p1_receipts_key ON receipts(key, kind);
-- The typed columns (r_*, filled by the provider's Python from the result it writes, ``receipt_typed``) and their reads.
CREATE INDEX receipts_create_cover ON receipts(key, r_session_id, r_target, r_route, r_lineage) WHERE kind = 'create';
CREATE INDEX receipts_create_target ON receipts(r_target) WHERE kind = 'create' AND r_target IS NOT NULL;
CREATE INDEX receipts_mutation_ops ON receipts(session_id, r_operation, r_status, r_session_id, r_revision, r_branched)
    WHERE kind = 'mutation';

-- Peer conversation boundaries.
CREATE TABLE peer_boundaries (
    source      TEXT    NOT NULL,
    session_key TEXT    NOT NULL,
    generation  INTEGER NOT NULL CHECK (generation >= 1),
    session_id  TEXT REFERENCES sessions(id) ON DELETE SET NULL,
    end_reason  TEXT    NOT NULL,
    at          REAL    NOT NULL,
    PRIMARY KEY (source, session_key, generation)
) STRICT, WITHOUT ROWID;
CREATE INDEX peer_boundaries_session ON peer_boundaries(session_id) WHERE session_id IS NOT NULL;  -- FK action index
-- The one update is session_id's ON DELETE SET NULL action: session_id cleared, every other column unchanged.
CREATE TRIGGER peer_boundaries_append_only BEFORE UPDATE ON peer_boundaries
WHEN NOT (new.session_id IS NULL AND old.session_id IS NOT NULL AND new.source IS old.source
          AND new.session_key IS old.session_key AND new.generation IS old.generation
          AND new.end_reason IS old.end_reason AND new.at IS old.at)
BEGIN SELECT RAISE(ABORT, 'peer_boundaries are append-only'); END;

-- Delegations.
CREATE TABLE delegations (
    id                   TEXT PRIMARY KEY,
    owner_run_id         TEXT REFERENCES runs(id) ON DELETE CASCADE,
    parent_session_id    TEXT,
    origin_route         TEXT NOT NULL,
    origin_session_id    TEXT NOT NULL DEFAULT '',
    origin_ui_session_id TEXT NOT NULL DEFAULT '',
    state                TEXT NOT NULL CHECK (state IN ('running','stalling','finalizing','completed','error','failed',
                                                        'failure','timeout','interrupted','stalled','unknown')),
    delivery_state       TEXT NOT NULL DEFAULT 'pending' CHECK (delivery_state IN ('pending','delivered','dropped')),
    delivery_attempts    INTEGER NOT NULL DEFAULT 0 CHECK (delivery_attempts >= 0),
    delivery_claim       TEXT,
    delivery_claimed_at  REAL,
    delivered_at         REAL,
    owner_pid            INTEGER,
    owner_started_at     INTEGER,
    task_text            TEXT CHECK (task_text IS NULL OR json_valid(task_text)),
    event_text           TEXT CHECK (event_text IS NULL OR json_valid(event_text)),
    result_text          TEXT CHECK (result_text IS NULL OR json_valid(result_text)),
    dispatched_at        REAL NOT NULL,
    completed_at         REAL,
    updated_at           REAL NOT NULL,
    CHECK ((delivery_claim IS NULL) = (delivery_claimed_at IS NULL)),
    CHECK (delivery_state != 'delivered' OR delivered_at IS NOT NULL)
) STRICT, WITHOUT ROWID;
CREATE INDEX delegations_delivery ON delegations(delivery_state, completed_at);
CREATE INDEX delegations_owner ON delegations(owner_run_id) WHERE owner_run_id IS NOT NULL;

-- Resumable subagents. owed and unit_id are read from record_text by the provider at every write of the record
-- (authority/_subagents.py), declared before it so a read of them never follows its overflow chain.
CREATE TABLE subagents (
    id               TEXT PRIMARY KEY,
    state            TEXT NOT NULL CHECK (state IN ('running','claimed','resumable','completed','stopped','superseded','expired')),
    stop_cause       TEXT CHECK (stop_cause IN ('gateway_shutdown')),
    pinned           INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0,1)),
    owner_pid        INTEGER,
    owner_started_at INTEGER,
    owed             INTEGER NOT NULL DEFAULT 0 CHECK (owed IN (0,1)),
    unit_id          ANY,
    record_text      TEXT NOT NULL CHECK (json_valid(record_text)),
    created_at       REAL NOT NULL,
    updated_at       REAL NOT NULL,
    expires_at       REAL
) STRICT, WITHOUT ROWID;
CREATE INDEX subagents_state ON subagents(state, updated_at);
CREATE INDEX subagents_owed ON subagents(state, unit_id) WHERE owed = 1;

-- Deliveries, with address-keyed obligations folded in.
CREATE TABLE deliveries (
    id                  TEXT PRIMARY KEY,
    turn_id             TEXT REFERENCES turns(id) ON DELETE CASCADE,
    subscription_id     TEXT REFERENCES subscriptions(id) ON DELETE CASCADE,
    kind                TEXT    NOT NULL DEFAULT 'message' CHECK (kind IN ('message')),
    chunk               INTEGER NOT NULL DEFAULT 0,
    session_key         TEXT,
    platform            TEXT,
    chat_id             TEXT,
    thread_id           TEXT,
    adapter_profile     TEXT,
    state               TEXT    NOT NULL CHECK (state IN ('pending','sending','delivered','failed','abandoned')),
    attempts            INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    platform_message_id TEXT,
    content             TEXT,
    owner_epoch         INTEGER REFERENCES epochs(epoch),
    owner_pid           INTEGER,
    owner_started_at    INTEGER,
    last_error          TEXT,
    routing_metadata    TEXT,
    created_at          REAL    NOT NULL,
    updated_at          REAL    NOT NULL,
    CHECK ((subscription_id IS NULL) = (platform IS NOT NULL)),
    CHECK (subscription_id IS NOT NULL OR (session_key IS NOT NULL AND chat_id IS NOT NULL AND content IS NOT NULL)),
    CHECK ((turn_id IS NULL) = (subscription_id IS NULL)),
    UNIQUE (turn_id, subscription_id, kind, chunk)
) STRICT, WITHOUT ROWID;
CREATE INDEX deliveries_address ON deliveries(session_key, state) WHERE session_key IS NOT NULL;
CREATE INDEX deliveries_subscription ON deliveries(subscription_id);
CREATE INDEX deliveries_obligations ON deliveries(state, updated_at) WHERE platform IS NOT NULL;

-- Handoffs.
CREATE TABLE handoffs (
    session_id   TEXT PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
    state        TEXT NOT NULL CHECK (state IN ('pending','running','completed','failed')),
    platform     TEXT,
    error        TEXT CHECK (error IS NULL OR length(error) <= 500),
    requested_at REAL NOT NULL,
    updated_at   REAL NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX handoffs_pending ON handoffs(state, requested_at) WHERE state IN ('pending','running');

-- The gateway routing index.
CREATE TABLE routes (
    route_scope TEXT NOT NULL,
    session_key TEXT NOT NULL,
    entry_text  TEXT NOT NULL CHECK (json_valid(entry_text)),
    session_ref TEXT,
    updated_at  REAL NOT NULL,
    UNIQUE (route_scope, session_key)
) STRICT;
CREATE INDEX routes_session ON routes(session_ref) WHERE session_ref IS NOT NULL;

-- Automations, keyed by the session.
CREATE TABLE automations (
    subject    TEXT NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('goal','loop','heartbeat')),
    status     TEXT,
    state_text TEXT NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE (subject, kind)
) STRICT;
CREATE TRIGGER sessions_delete_automations BEFORE DELETE ON sessions
BEGIN
    DELETE FROM automations WHERE subject = old.id;
END;
-- An ended session runs no turn, whichever of the end paths closed it (legacy ``sessions_turn_clock_end``).
CREATE TRIGGER sessions_turn_clock_end AFTER UPDATE OF ended_at ON sessions
WHEN new.ended_at IS NOT NULL
BEGIN
    UPDATE session_runtime SET turn_started_at = NULL WHERE session_id = new.id AND turn_started_at IS NOT NULL;
END;

-- Chat labels.
CREATE TABLE chat_labels (
    platform   TEXT NOT NULL,
    scope_id   TEXT NOT NULL,
    chat_id    TEXT NOT NULL,
    chat_name  TEXT,
    chat_topic TEXT,
    updated_at REAL NOT NULL,
    PRIMARY KEY (platform, scope_id, chat_id)
) STRICT, WITHOUT ROWID;

-- Telegram DM topic mode and bindings.
CREATE TABLE topic_modes (
    profile_name                  TEXT NOT NULL DEFAULT 'default',
    chat_id                       TEXT NOT NULL,
    user_id                       TEXT NOT NULL,
    enabled                       INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0,1)),
    has_topics_enabled            INTEGER CHECK (has_topics_enabled IN (0,1)),
    allows_users_to_create_topics INTEGER CHECK (allows_users_to_create_topics IN (0,1)),
    capability_checked_at         REAL,
    intro_message_id              TEXT,
    pinned_message_id             TEXT,
    activated_at                  REAL NOT NULL,
    updated_at                    REAL NOT NULL,
    PRIMARY KEY (profile_name, chat_id)
) STRICT, WITHOUT ROWID;
CREATE TABLE topic_bindings (
    profile_name TEXT NOT NULL DEFAULT 'default',
    chat_id      TEXT NOT NULL,
    thread_id    TEXT NOT NULL,
    user_id      TEXT NOT NULL,
    session_key  TEXT NOT NULL,
    session_id   TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    managed_mode TEXT NOT NULL DEFAULT 'auto' CHECK (managed_mode IN ('auto','restored')),
    linked_at    REAL NOT NULL,
    updated_at   REAL NOT NULL,
    PRIMARY KEY (profile_name, chat_id, thread_id)
) STRICT, WITHOUT ROWID;
CREATE INDEX topic_bindings_session ON topic_bindings(session_id);

-- The residual declared key/value table.
CREATE TABLE state_meta (
    key        TEXT NOT NULL UNIQUE CHECK (length(key) > 0),
    value      TEXT NOT NULL,
    updated_at REAL NOT NULL DEFAULT (unixepoch('subsec'))
) STRICT;
-- Only a changed value moves updated_at: a no-op upsert of the stored value writes no page.
CREATE TRIGGER state_meta_touch AFTER UPDATE OF value ON state_meta WHEN OLD.value IS NOT NEW.value
BEGIN UPDATE state_meta SET updated_at = unixepoch('subsec') WHERE rowid = new.rowid; END;

-- Foreign-key action index: a delete of a prefix row never scans messages.
CREATE INDEX messages_prefix_sha ON messages(prefix_sha256) WHERE prefix_sha256 IS NOT NULL;

-- A session with ledger rows cannot be deleted until its turns and runs are retired to receipts.
CREATE TRIGGER sessions_ledger_delete_guard BEFORE DELETE ON sessions
WHEN EXISTS (SELECT 1 FROM turns WHERE session_id = old.id)
  OR EXISTS (SELECT 1 FROM runs  WHERE session_id = old.id)
BEGIN SELECT RAISE(ABORT, 'Refused to delete a session that still has turns or runs: retire them to receipts first'); END;

-- ---------- runtime: host-local, losable controller state ----------
CREATE TABLE backends (
    id             TEXT PRIMARY KEY,
    profile        TEXT    NOT NULL DEFAULT '',
    pid            INTEGER NOT NULL,
    host           TEXT    NOT NULL DEFAULT '',
    started_at     REAL    NOT NULL,
    last_heartbeat REAL    NOT NULL
) STRICT, WITHOUT ROWID;

-- Controller state keyed by the session, with the viewer close record and sidecars.
CREATE TABLE session_runtime (
    session_id                   TEXT PRIMARY KEY,
    activity_at                  REAL,
    activity_description         TEXT,
    activity_provenance          TEXT,
    -- When the turn now running on the session started; NULL while it is idle.
    turn_started_at              REAL,
    compaction_cooldown_until    REAL,
    compaction_error             TEXT,
    compaction_fallback_streak   INTEGER NOT NULL DEFAULT 0,
    compaction_ineffective_count INTEGER NOT NULL DEFAULT 0,
    compaction_overload_streak   INTEGER NOT NULL DEFAULT 0,
    compaction_recovery_deadline REAL,
    prompt_cache_clock_json      TEXT,
    viewer_closed_at             REAL,
    viewer_close_record          TEXT,
    prompt_refresh_epoch         INTEGER NOT NULL DEFAULT 0,
    sidecars_json                TEXT CHECK (sidecars_json IS NULL OR json_valid(sidecars_json)),
    updated_at                   REAL NOT NULL,
    CHECK (viewer_close_record IS NULL OR viewer_closed_at IS NOT NULL)
) STRICT, WITHOUT ROWID;
CREATE INDEX session_runtime_activity ON session_runtime(activity_at) WHERE activity_at IS NOT NULL;
CREATE INDEX session_runtime_close ON session_runtime(session_id) WHERE viewer_close_record IS NOT NULL;
-- No foreign key: a viewer close or refresh epoch is stored for its id whether or not the session row exists.
CREATE TRIGGER sessions_delete_runtime BEFORE DELETE ON sessions
BEGIN
    DELETE FROM session_runtime WHERE session_id = old.id;
END;

CREATE TABLE subscription_runtime (
    subscription_id        TEXT PRIMARY KEY,
    hygiene_failure_streak INTEGER NOT NULL DEFAULT 0,
    updated_at             REAL NOT NULL
) STRICT, WITHOUT ROWID;

-- Chat hygiene keyed by session key.
CREATE TABLE hygiene_runtime (
    session_key    TEXT PRIMARY KEY,
    failure_streak INTEGER NOT NULL DEFAULT 0 CHECK (failure_streak >= 0),
    updated_at     REAL NOT NULL
) STRICT, WITHOUT ROWID;
"""


# ---------- the typed columns of turns and receipts, filled by the provider's Python ----------
# Every statement that writes turns.payload_json or receipts.result_json writes these columns from the same body, as
# numbered parameters: no JSON function in a write statement. A column holds what the provider's decode of the body
# yields: the last of duplicated members (a decoded dict), a JSON type name for the *_type columns, NULL where the
# member or an object on its path is absent; a non-string owner (r_session_id) or target (r_target) is NULL, and
# r_lineage is the compact JSON text of an array or NULL.
TURN_TYPED = ("p_platform", "p_no_automation", "p_api_media_type", "p_api_history_type", "p_att_media_type",
              "p_native_media_type")
RECEIPT_TYPED = ("r_session_id", "r_lineage", "r_target", "r_route", "r_operation", "r_status", "r_revision",
                 "r_branched")
# The members the typed columns read, as paths from the body's top object (the duplicated-key refusal reads these).
TURN_PATHS = (("native_text_v1", "source", "platform"), ("native_text_v1", "automation"), ("api_turn_v1", "media"),
              ("api_turn_v1", "history"), ("attachments_v1", "media"), ("native_text_v1", "media"))
RECEIPT_PATHS = (("session_id",), ("lineage",), ("entry", "session_id"), ("route",), ("operation",), ("status",),
                 ("revision",), ("branched_session_id",))
_INT64 = 1 << 63


def _text(value: str) -> str:
    """``value`` bindable as SQLite TEXT: a split surrogate pair re-joined, a lone surrogate replaced."""
    if value.isascii():
        return value
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return value


def _cell(value):
    """A decoded JSON member as the SQLite value ``json_each`` gives it: true/false as 1/0, an object or array as
    its compact JSON text."""
    if value is None or isinstance(value, float):
        return value
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        if -_INT64 <= value < _INT64:
            return value
        try:
            return float(value)
        except OverflowError:  # beyond the real range: SQLite reads it as an infinity of its sign
            return math.inf if value > 0 else -math.inf
    if isinstance(value, str):
        return _text(value)
    return _text(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _type(value) -> str:
    """The ``json_type`` name of a decoded JSON member."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "real"
    if isinstance(value, str):
        return "text"
    return "object" if isinstance(value, Mapping) else "array"


def _member(body, *path):
    """``(present, value)`` of the member at ``path`` when every step is an object."""
    for key in path:
        if not isinstance(body, Mapping) or key not in body:
            return False, None
        body = body[key]
    return True, body


def _typed(body, *path):
    present, value = _member(body, *path)
    return _type(value) if present else None


def turn_typed(payload) -> tuple:
    """The six typed columns of a turn from its decoded payload, in ``TURN_TYPED`` order."""
    present, platform = _member(payload, "native_text_v1", "source", "platform")
    present_auto, automation = _member(payload, "native_text_v1", "automation")
    return (_cell(platform) if present else None, 0 if present_auto and automation is not None else 1,
            _typed(payload, "api_turn_v1", "media"), _typed(payload, "api_turn_v1", "history"),
            _typed(payload, "attachments_v1", "media"), _typed(payload, "native_text_v1", "media"))


_SPACE = re.compile(r"[ \t\n\r]*")
_INSIGNIFICANT = re.compile(r'("(?:[^"\\]|\\.)*")|[ \t\n\r]+', re.DOTALL)
_DECODER = json.JSONDecoder()
_scanstring = json.decoder.scanstring  # ty: ignore[missing-attribute]  # typeshed omits it


def _past_space(text: str, at: int) -> int:
    """The first position at or after ``at`` that holds no JSON whitespace."""
    return _SPACE.match(text, at).end()  # ty: ignore[missing-union-attribute]  # ``*`` always matches


def _members_text(text: str) -> dict:
    """``{key: the text of its value}`` of the top object of the JSON ``text`` (the last of a duplicated member)."""
    out: dict = {}
    at = _past_space(text, 0)
    if text[at:at + 1] != "{":
        return out
    at = _past_space(text, at + 1)
    while text[at:at + 1] == '"':
        key, at = _scanstring(text, at + 1)
        at = _past_space(text, _past_space(text, at) + 1)     # past the colon
        end = _DECODER.raw_decode(text, at)[1]
        out[key] = text[at:end]
        at = _past_space(text, end)
        if text[at:at + 1] != ",":
            break
        at = _past_space(text, at + 1)
    return out


def receipt_typed(result, stored: Optional[str] = None) -> tuple:
    """The eight typed columns of a receipt from its decoded ``result``, in ``RECEIPT_TYPED`` order. ``stored`` is the
    text written with it: an object or array member is SQLite's own value of it, its text in ``stored`` without the
    insignificant whitespace (what ``json_extract`` gave the reads this replaces, escapes and number tokens as
    written), not a re-encoding. Every provider write passes it; without it (a test's seed) such a member is its
    compact Python encoding."""
    texts: list = []

    def string(*path):
        value = _member(result, *path)[1]
        return _text(value) if isinstance(value, str) else None

    def cell(key):
        value = _member(result, key)[1]
        if not isinstance(value, (Mapping, list, tuple)):
            return _cell(value)
        if stored is None:
            return _cell(value)
        if not texts:
            texts.append(_members_text(stored))
        raw = texts[0].get(key)
        return _text(_INSIGNIFICANT.sub(lambda m: m.group(1) or "", raw)) if raw is not None else _cell(value)

    lineage = _member(result, "lineage")[1]
    return (string("session_id"), cell("lineage") if isinstance(lineage, (list, tuple)) else None,
            string("entry", "session_id"), *(cell(key) for key in
                                             ("route", "operation", "status", "revision", "branched_session_id")))


def receipt_typed_text(text) -> tuple:
    """``receipt_typed`` of a stored result text (NULL: every column NULL). A text that does not decode raises, so it
    is never read as an absent body."""
    return (None,) * len(RECEIPT_TYPED) if text is None else receipt_typed(json.loads(text), text)


class _Members(dict):
    """A decoded object that remembers which of its keys appeared more than once."""

    def __init__(self, pairs):
        super().__init__(pairs)
        duplicated: set = set()
        if len(self) != len(pairs):          # one pass, only when some key repeats
            seen: set = set()
            for key, _value in pairs:
                (duplicated if key in seen else seen).add(key)
        self.duplicated = frozenset(duplicated)


def duplicated_member(text, paths) -> Optional[str]:
    """The first member on ``paths`` (``TURN_PATHS`` or ``RECEIPT_PATHS``) that ``text`` holds more than once in an
    object on the path, as a dotted path; None when there is none or ``text`` is no JSON."""
    try:
        body = json.loads(text, object_pairs_hook=_Members)
    except (TypeError, ValueError):
        return None
    for path in paths:
        node = body
        for depth, key in enumerate(path):
            if not isinstance(node, _Members):
                break
            if key in node.duplicated:
                return ".".join(path[:depth + 1])
            node = node.get(key)
    return None
