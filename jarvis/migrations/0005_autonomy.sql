-- Work to do later or in the background. A worker takes it with a lease; the token fences off a
-- worker that lost it.
CREATE TABLE tasks (
    id               uuid PRIMARY KEY,
    user_id          uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    kind             text NOT NULL,
    title            text NOT NULL,
    payload          jsonb NOT NULL,
    status           text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    idempotency_key  text,
    attempts         int NOT NULL DEFAULT 0,
    max_attempts     int NOT NULL CHECK (max_attempts > 0),
    available_at     timestamptz NOT NULL DEFAULT now(),
    cancel_requested boolean NOT NULL DEFAULT false,
    lease_token      bigint NOT NULL DEFAULT 0,
    lease_owner      text NOT NULL DEFAULT '',
    lease_until      timestamptz,
    schedule_id      uuid,
    run_id           uuid REFERENCES runs (id) ON DELETE SET NULL,
    result           text NOT NULL DEFAULT '',
    error            text NOT NULL DEFAULT '',
    created_at       timestamptz NOT NULL DEFAULT now(),
    finished_at      timestamptz,
    UNIQUE (user_id, idempotency_key)
);
CREATE INDEX tasks_claim_idx ON tasks (available_at) WHERE status IN ('queued', 'running');
CREATE INDEX tasks_user_idx ON tasks (user_id, created_at DESC);

CREATE TABLE schedules (
    id           uuid PRIMARY KEY,
    user_id      uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    name         text NOT NULL,
    prompt       text NOT NULL,
    spec         text NOT NULL,
    timezone     text NOT NULL,
    -- Tool IDs the runs may use; NULL for everything the user may use.
    tools        text[],
    enabled      boolean NOT NULL DEFAULT true,
    next_run_at  timestamptz,
    last_run_at  timestamptz,
    -- What happened at the last due time, when it did not simply run.
    note         text NOT NULL DEFAULT '',
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, name)
);
CREATE INDEX schedules_due_idx ON schedules (next_run_at) WHERE enabled;
ALTER TABLE tasks ADD CONSTRAINT tasks_schedule_fk FOREIGN KEY (schedule_id) REFERENCES schedules (id) ON DELETE SET NULL;

CREATE TABLE skills (
    id             uuid PRIMARY KEY,
    user_id        uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    name           text NOT NULL,
    active_version int,
    created_at     timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, name)
);

-- Versions never change after they are written; only their status does.
CREATE TABLE skill_versions (
    skill_id    uuid NOT NULL REFERENCES skills (id) ON DELETE CASCADE,
    version     int NOT NULL,
    description text NOT NULL,
    content     text NOT NULL,
    origin      text NOT NULL CHECK (origin IN ('user', 'agent')),
    status      text NOT NULL CHECK (status IN ('draft', 'active', 'rejected', 'retired')),
    reason      text NOT NULL DEFAULT '',
    created_at  timestamptz NOT NULL DEFAULT now(),
    decided_at  timestamptz,
    PRIMARY KEY (skill_id, version)
);
CREATE UNIQUE INDEX skill_versions_one_active ON skill_versions (skill_id) WHERE status = 'active';
