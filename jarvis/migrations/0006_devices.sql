-- A gateway is a process in the user's network. It calls the API; the API never calls it.
CREATE TABLE gateways (
    id           uuid PRIMARY KEY,
    user_id      uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    name         text NOT NULL,
    token_hash   bytea NOT NULL UNIQUE,
    -- One start of the gateway process, and one start of its machine.
    instance_id  text NOT NULL DEFAULT '',
    boot_id      text NOT NULL DEFAULT '',
    version      text NOT NULL DEFAULT '',
    last_seen_at timestamptz,
    created_at   timestamptz NOT NULL DEFAULT now(),
    revoked_at   timestamptz
);
CREATE UNIQUE INDEX gateways_name ON gateways (user_id, name) WHERE revoked_at IS NULL;

-- What each gateway says it can control. Addresses stay in the gateway's own configuration.
CREATE TABLE devices (
    id          uuid PRIMARY KEY,
    user_id     uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    gateway_id  uuid NOT NULL REFERENCES gateways (id) ON DELETE CASCADE,
    name        text NOT NULL,
    kind        text NOT NULL,
    actions     text[] NOT NULL,
    -- The device is the machine the gateway runs on.
    is_host     boolean NOT NULL DEFAULT false,
    state       text NOT NULL DEFAULT 'unknown',
    observed_at timestamptz,
    UNIQUE (gateway_id, name)
);
CREATE INDEX devices_user_idx ON devices (user_id);

CREATE TABLE device_commands (
    id              uuid PRIMARY KEY,
    user_id         uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    gateway_id      uuid NOT NULL REFERENCES gateways (id) ON DELETE CASCADE,
    device_id       uuid NOT NULL REFERENCES devices (id) ON DELETE CASCADE,
    action          text NOT NULL,
    -- True when doing it twice is harmless, so it may be handed out again after an interruption.
    repeatable      boolean NOT NULL,
    idempotency_key text NOT NULL,
    status          text NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'leased', 'executing', 'succeeded', 'failed', 'expired', 'unknown')),
    lease_token     bigint NOT NULL DEFAULT 0,
    lease_until     timestamptz,
    expires_at      timestamptz NOT NULL,
    state           text NOT NULL DEFAULT '',
    detail          text NOT NULL DEFAULT '',
    created_at      timestamptz NOT NULL DEFAULT now(),
    started_at      timestamptz,
    finished_at     timestamptz,
    UNIQUE (user_id, idempotency_key)
);
CREATE INDEX device_commands_open_idx ON device_commands (gateway_id, created_at) WHERE finished_at IS NULL;
