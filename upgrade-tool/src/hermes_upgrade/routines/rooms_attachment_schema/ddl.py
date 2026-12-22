"""Literal tagged attachment declarations (identical text 0.22.1 through 1.0.2)."""

# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:355-363; changes: none.
BLOBS = """CREATE TABLE IF NOT EXISTS hosted_room_attachment_blobs (
                blob_id TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL UNIQUE,
                size INTEGER NOT NULL CHECK (size > 0),
                ref_count INTEGER NOT NULL CHECK (ref_count > 0),
                created_at REAL NOT NULL
            )"""

# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:364-384; changes: none.
ATTACHMENTS = """CREATE TABLE IF NOT EXISTS hosted_room_attachments (
                attachment_id TEXT PRIMARY KEY,
                upload_id TEXT NOT NULL,
                room_id TEXT NOT NULL,
                event_id TEXT,
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                size INTEGER NOT NULL CHECK (size > 0),
                mime TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                blob_id TEXT NOT NULL,
                recipient_member_ids_json TEXT NOT NULL DEFAULT '[]',
                viewer_access INTEGER NOT NULL DEFAULT 0 CHECK (viewer_access IN (0, 1)),
                state TEXT NOT NULL CHECK (state IN ('uploaded', 'committed', 'disbanded')),
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                expires_at REAL,
                UNIQUE (room_id, upload_id),
                FOREIGN KEY (blob_id) REFERENCES hosted_room_attachment_blobs(blob_id)
            )"""

# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:390-394; changes: none.
VIEWER_ACCESS = """ALTER TABLE hosted_room_attachments
                   ADD COLUMN viewer_access INTEGER NOT NULL DEFAULT 0"""

# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:395-396; changes: none.
CATALOG_NAME = """ALTER TABLE hosted_room_attachments ADD COLUMN catalog_name TEXT"""

# Copied from hermes-agent v0.22.1 gateway/hosted_room_attachments.py:403-414; changes: tuple.
INDEXES = (
    """CREATE INDEX IF NOT EXISTS idx_hosted_room_attachments_room_state
               ON hosted_room_attachments(room_id, state, created_at)""",
    """CREATE INDEX IF NOT EXISTS idx_hosted_room_attachments_expiry
               ON hosted_room_attachments(expires_at)""",
    """CREATE INDEX IF NOT EXISTS idx_hosted_room_attachments_event
               ON hosted_room_attachments(room_id, event_id)""",
)
