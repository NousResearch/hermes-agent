"""sqlite-v2 projections.db: everything derived, rebuildable from state.db alone.
The file stamp (application_id 'HPJ1', user_version ``_ddl.SCHEMA_VERSION``) and the file pragmas are applied by _ddl.initialize.
"""

SQL = """\
-- Layout stamp and the job lease that elects the one runner.
CREATE TABLE projection_state (
    singleton      INTEGER PRIMARY KEY CHECK (singleton = 1),
    store_id       TEXT    NOT NULL,
    layout_version INTEGER NOT NULL,
    job_holder     TEXT,
    job_expires_at REAL,
    deferred_total   INTEGER,  -- a deferred search rebuild's progress, apart from the feeder cursor
    deferred_indexed INTEGER
) STRICT;

-- The store-wide fold watermarks and default-filter totals.
CREATE TABLE rollup_state (
    singleton       INTEGER PRIMARY KEY CHECK (singleton = 1),
    msg_through     INTEGER NOT NULL DEFAULT 0,
    usage_through   INTEGER NOT NULL DEFAULT 0,
    runtime_through REAL    NOT NULL DEFAULT 0,
    folded_at       REAL    NOT NULL DEFAULT 0,
    full_at         REAL    NOT NULL DEFAULT 0,
    drift_rows      INTEGER NOT NULL DEFAULT 0,
    session_count   INTEGER NOT NULL DEFAULT 0,
    total_tokens    INTEGER NOT NULL DEFAULT 0,
    total_cost_usd  REAL    NOT NULL DEFAULT 0
) STRICT;

-- One row per session with its own (head_seq, usage_through) watermarks; usage_through is the last column, the position
-- an ALTER TABLE ADD COLUMN gives a migrated store. No project id here: it lives on session_views.
CREATE TABLE session_rollup (
    session_id         TEXT PRIMARY KEY,
    head_seq           INTEGER NOT NULL,
    live_count         INTEGER NOT NULL,
    tool_call_count    INTEGER NOT NULL,
    first_user_seq     INTEGER,
    last_msg_at        REAL,
    last_activity_at   REAL    NOT NULL,
    api_calls          INTEGER NOT NULL DEFAULT 0,
    input_tokens       INTEGER NOT NULL DEFAULT 0,
    output_tokens      INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens  INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens   INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL    NOT NULL DEFAULT 0,
    actual_cost_usd    REAL    NOT NULL DEFAULT 0,
    cost_status        TEXT,
    cost_source        TEXT,
    pricing_version    TEXT,
    entry_count        INTEGER NOT NULL DEFAULT 0,
    usage_through      INTEGER NOT NULL DEFAULT 0
) STRICT, WITHOUT ROWID;
CREATE INDEX session_rollup_recent ON session_rollup(last_activity_at DESC);

-- Entry-level contentless postings, docid = state.db messages.id; detail=full (default) is mandatory on a
-- contentless table (guard_fts_ddl checks every FTS5 statement of this file before it runs).
CREATE VIRTUAL TABLE search_msg USING fts5(content, tool_name, tool_calls, content='', contentless_delete=1, tokenize='unicode61');
CREATE VIRTUAL TABLE search_trigram USING fts5(content, tool_name, content='', contentless_delete=1, tokenize='trigram');

-- Per-entry metadata so a search filters without touching state.db on misses.
CREATE TABLE search_doc (
    docid      INTEGER PRIMARY KEY,
    message_id INTEGER NOT NULL,
    session_id TEXT    NOT NULL,
    seq        INTEGER NOT NULL,
    ts         REAL    NOT NULL,
    flags      INTEGER NOT NULL
) STRICT;
CREATE INDEX search_doc_session ON search_doc(session_id);

-- The feeder cursor and the BM25 averages debt a purge leaves for its second transaction.
CREATE TABLE search_state (
    singleton           INTEGER PRIMARY KEY CHECK (singleton = 1),
    indexed_through_msg INTEGER NOT NULL DEFAULT 0,
    avg_debt            TEXT    NOT NULL DEFAULT '{}'
) STRICT;

-- Docids of deleted entries, drained by the purge job.
CREATE TABLE search_purge (docid INTEGER PRIMARY KEY) STRICT;
"""
