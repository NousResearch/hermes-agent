"""The idle-store schema upgrade through the admin door: a report, never an exception, and a writable handle only."""

from __future__ import annotations

import pytest

from persistence import PermanentStoreError
from persistence.core.admin import PHYSICAL_ADMIN, AdminUnsupported
from tests.fixtures.storage_seed import seed_session


def _admin(backend, target, *, read_only):
    admin = backend.open_store_admin(target, read_only=read_only)
    if not backend.capabilities.physical_admin:
        # CONTRACT: a backend without physical admin answers the door; the upgrade never runs there.
        assert isinstance(admin, AdminUnsupported) and admin.capability == PHYSICAL_ADMIN
        return None
    return admin


def test_a_current_store_reports_nothing_upgraded(backend, scope_a):
    admin = _admin(backend, scope_a, read_only=False)
    if admin is None:
        return
    seed_session(backend.open(scope_a), "kept", "cli")
    # CONTRACT: a store already at the declared schema is left as it is and reported so, with no error.
    assert admin.upgrade_declarative_schema() == {"upgraded": False, "error": None}
    assert admin.schema_drift_reason() is None


def test_a_read_only_handle_refuses_the_upgrade(backend, scope_a):
    admin = _admin(backend, scope_a, read_only=True)
    if admin is None:
        return
    seed_session(backend.open(scope_a), "kept", "cli")
    # CONTRACT: the upgrade writes, so a read-only handle refuses it before touching the store.
    with pytest.raises(PermanentStoreError):
        admin.upgrade_declarative_schema()


def test_an_unreadable_file_is_reported_not_raised(backend, tmp_path):
    damaged = tmp_path / "damaged" / "state.db"
    damaged.parent.mkdir()
    damaged.write_bytes(b"not a database" * 64)
    admin = _admin(backend, damaged, read_only=False)
    if admin is None:
        return
    # CONTRACT: a file that cannot be read is an error in the report; nothing is upgraded and nothing is written.
    report = admin.upgrade_declarative_schema()
    assert report["upgraded"] is False and report["error"]
    assert damaged.read_bytes() == b"not a database" * 64
