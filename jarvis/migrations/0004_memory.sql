-- profile and notes are small and enter every prompt; facts are searched when they matter.
CREATE TABLE memories (
    id           uuid PRIMARY KEY,
    user_id      uuid NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    kind         text NOT NULL CHECK (kind IN ('profile', 'notes', 'fact')),
    content      text NOT NULL CHECK (content <> ''),
    -- Who said it. What the agent records is not a fact until the user confirms it.
    origin       text NOT NULL CHECK (origin IN ('user_stated', 'agent_recorded')),
    confirmed_at timestamptz,
    created_at   timestamptz NOT NULL DEFAULT now(),
    updated_at   timestamptz NOT NULL DEFAULT now(),
    search       tsvector GENERATED ALWAYS AS (to_tsvector('simple', immutable_unaccent(content))) STORED
);
CREATE UNIQUE INDEX memories_no_duplicates ON memories (user_id, kind, md5(content));
CREATE INDEX memories_search_idx ON memories USING gin (search);

-- The working plan of a session. It survives the compaction of the conversation.
CREATE TABLE session_plans (
    session_id uuid PRIMARY KEY REFERENCES sessions (id) ON DELETE CASCADE,
    items      jsonb NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);
