"""sqlite-v2 payloads.db: immutable bodies by content hash, written and committed before a state row names them.
The file stamp (application_id 'HPL1', user_version ``_ddl.SCHEMA_VERSION``) and the file pragmas are applied by _ddl.initialize.
"""

SQL = """\
CREATE TABLE payloads (
    sha256     TEXT PRIMARY KEY CHECK (length(sha256) = 64),
    size       INTEGER NOT NULL,
    media_type TEXT    NOT NULL,
    encoding   TEXT    NOT NULL DEFAULT 'identity' CHECK (encoding IN ('identity','zstd')),
    data       BLOB    NOT NULL,
    created_at REAL    NOT NULL
) STRICT;
"""
