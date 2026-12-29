-- A session is one conversation. Its system prompt and tool list are fixed when it is created, so
-- the provider's prefix cache keeps matching.
CREATE TABLE sessions (
    id            uuid PRIMARY KEY,
    user_id       uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    kind          text NOT NULL CHECK (kind IN ('interactive', 'background', 'subagent')),
    title         text NOT NULL DEFAULT '',
    system_prompt text NOT NULL,
    tools         text[] NOT NULL,
    permissions   text[] NOT NULL,
    -- Attended sessions have a person who can answer an approval.
    attended      boolean NOT NULL,
    depth         int NOT NULL DEFAULT 0,
    created_at    timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now(),
    archived_at   timestamptz
);
CREATE INDEX sessions_user_idx ON sessions (user_id, updated_at DESC);

CREATE TABLE runs (
    id               uuid PRIMARY KEY,
    session_id       uuid NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    user_id          uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    parent_run_id    uuid REFERENCES runs (id) ON DELETE CASCADE,
    status           text NOT NULL CHECK (status IN ('queued', 'running', 'waiting_approval', 'succeeded', 'failed', 'cancelled')),
    stop_reason      text NOT NULL DEFAULT '',
    error            text NOT NULL DEFAULT '',
    idempotency_key  text,
    iterations       int NOT NULL DEFAULT 0,
    max_iterations   int NOT NULL CHECK (max_iterations > 0),
    input_tokens     bigint NOT NULL DEFAULT 0,
    output_tokens    bigint NOT NULL DEFAULT 0,
    token_budget     bigint NOT NULL CHECK (token_budget > 0),
    active_ms        bigint NOT NULL DEFAULT 0,
    -- Times the run was taken since it last made progress. It stops a run that crashes its process.
    attempts         int NOT NULL DEFAULT 0,
    cancel_requested boolean NOT NULL DEFAULT false,
    lease_token      bigint NOT NULL DEFAULT 0,
    lease_owner      text NOT NULL DEFAULT '',
    lease_until      timestamptz,
    available_at     timestamptz NOT NULL DEFAULT now(),
    created_at       timestamptz NOT NULL DEFAULT now(),
    started_at       timestamptz,
    finished_at      timestamptz,
    UNIQUE (user_id, idempotency_key)
);
CREATE UNIQUE INDEX runs_one_active_per_session ON runs (session_id) WHERE status IN ('queued', 'running', 'waiting_approval');
CREATE INDEX runs_claim_idx ON runs (available_at) WHERE status IN ('queued', 'running');
CREATE INDEX runs_parent_idx ON runs (parent_run_id) WHERE parent_run_id IS NOT NULL;
CREATE INDEX runs_user_idx ON runs (user_id, created_at DESC);

CREATE TABLE messages (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    session_id   uuid NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
    run_id       uuid REFERENCES runs (id) ON DELETE SET NULL,
    seq          int NOT NULL,
    role         text NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
    kind         text NOT NULL DEFAULT 'message' CHECK (kind IN ('message', 'steer', 'notice', 'summary', 'pruned')),
    content      text NOT NULL,
    -- Recalled memories shown to the model next to a user message, kept apart from the user's words.
    context      text NOT NULL DEFAULT '',
    reasoning    text NOT NULL DEFAULT '',
    tool_calls   jsonb,
    tool_call_id text NOT NULL DEFAULT '',
    tool_name    text NOT NULL DEFAULT '',
    -- Replaced by a summary: out of the model's context, still readable and searchable.
    compacted    boolean NOT NULL DEFAULT false,
    created_at   timestamptz NOT NULL DEFAULT now(),
    search       tsvector GENERATED ALWAYS AS (
        CASE WHEN role IN ('user', 'assistant') AND kind IN ('message', 'steer')
             THEN to_tsvector('simple', immutable_unaccent(left(content, 100000))) END) STORED
);
CREATE UNIQUE INDEX messages_active_seq ON messages (session_id, seq) WHERE NOT compacted;
CREATE INDEX messages_session_idx ON messages (session_id, id);
CREATE INDEX messages_search_idx ON messages USING gin (search);

CREATE TABLE run_events (
    run_id     uuid NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    seq        bigint NOT NULL,
    type       text NOT NULL,
    data       jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, seq)
);

-- Messages the user sends to a run in progress. They join the transcript between two inferences.
CREATE TABLE run_inputs (
    id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id     uuid NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    content    text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    applied_at timestamptz
);
CREATE INDEX run_inputs_pending ON run_inputs (run_id, id) WHERE applied_at IS NULL;
