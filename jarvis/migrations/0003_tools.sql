CREATE TABLE tool_executions (
    id           uuid PRIMARY KEY,
    run_id       uuid NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    user_id      uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    tool_call_id text NOT NULL,
    tool_id      text NOT NULL,
    arguments    jsonb NOT NULL,
    args_digest  text NOT NULL,
    status       text NOT NULL CHECK (status IN ('waiting_approval', 'running', 'succeeded', 'failed', 'denied', 'unknown')),
    -- What the model reads. The complete output stays in full_output when it was too long for that.
    result       text NOT NULL DEFAULT '',
    full_output  text,
    error_kind   text NOT NULL DEFAULT '',
    created_at   timestamptz NOT NULL DEFAULT now(),
    started_at   timestamptz,
    finished_at  timestamptz,
    UNIQUE (run_id, tool_call_id)
);
CREATE INDEX tool_executions_user_idx ON tool_executions (user_id, created_at DESC);

CREATE TABLE approvals (
    id           uuid PRIMARY KEY,
    execution_id uuid NOT NULL UNIQUE REFERENCES tool_executions (id) ON DELETE CASCADE,
    run_id       uuid NOT NULL REFERENCES runs (id) ON DELETE CASCADE,
    user_id      uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    tool_id      text NOT NULL,
    arguments    jsonb NOT NULL,
    args_digest  text NOT NULL,
    reason       text NOT NULL,
    status       text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'denied', 'expired')),
    note         text NOT NULL DEFAULT '',
    created_at   timestamptz NOT NULL DEFAULT now(),
    expires_at   timestamptz NOT NULL,
    decided_at   timestamptz
);
CREATE INDEX approvals_pending_idx ON approvals (user_id, created_at) WHERE status = 'pending';

CREATE TABLE tool_policies (
    user_id    uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    tool_id    text NOT NULL,
    verdict    text NOT NULL CHECK (verdict IN ('allow', 'ask', 'deny')),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, tool_id)
);
