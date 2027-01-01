"""Contract tests for ``gateway.platforms.api_server_files_store.FilesStore``.

Defines the contract Task 5 implements: a per-profile, on-disk file store
whose home comes from ``get_hermes_home`` (patched here to ``tmp_path``),
whose records are plain metadata dicts (no bytes), and whose uploads are
capped by ``gateway.platforms.base.get_inbound_media_max_bytes``.
"""

import hashlib
import json
import stat

import pytest

from gateway.platforms.api_server_files_store import FilesStore


def bind_home(monkeypatch, home):
    """Point the store module's ``get_hermes_home`` at ``home``.

    Re-bind before every operation so the tests pass whether the store
    resolves its home eagerly (at construction) or lazily (per call).
    """
    monkeypatch.setattr(
        "gateway.platforms.api_server_files_store.get_hermes_home",
        lambda: home,
    )


@pytest.fixture()
def store(tmp_path, monkeypatch):
    bind_home(monkeypatch, tmp_path)
    return FilesStore()


def test_upload_round_trip(store):
    data = b"hello attachments"
    record = store.upload(
        filename="notes.txt", data=data, mime_type="text/plain"
    )

    assert record["id"].startswith("file_")
    assert record["filename"] == "notes.txt"
    assert record["mime_type"] == "text/plain"
    assert record["size"] == len(data)
    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["created_at"]

    assert store.read(record["id"]) == data
    assert any(entry["id"] == record["id"] for entry in store.list_files())

    metadata = store.get(record["id"])
    assert metadata["id"] == record["id"]
    assert metadata["filename"] == "notes.txt"
    assert metadata["mime_type"] == "text/plain"
    assert metadata["size"] == len(data)
    assert metadata["sha256"] == record["sha256"]
    assert metadata["created_at"] == record["created_at"]
    assert "data" not in metadata
    assert "bytes" not in metadata
    assert "content" not in metadata


def test_upload_over_cap_raises_value_error(store, monkeypatch):
    monkeypatch.setattr(
        "gateway.platforms.base.get_inbound_media_max_bytes", lambda: 4
    )

    with pytest.raises(ValueError):
        store.upload(filename="big.bin", data=b"12345", mime_type="application/octet-stream")


def test_unknown_id(store):
    assert store.get("file_does_not_exist") is None
    assert store.read("file_does_not_exist") is None
    assert store.delete("file_does_not_exist") is False


def test_delete_known_id(store):
    record = store.upload(
        filename="gone.txt", data=b"bye", mime_type="text/plain"
    )

    assert store.delete(record["id"]) is True
    assert store.read(record["id"]) is None
    assert store.get(record["id"]) is None
    assert record["id"] not in [entry["id"] for entry in store.list_files()]


def test_profile_isolation(tmp_path, monkeypatch):
    home_a = tmp_path / "home_a"
    home_b = tmp_path / "home_b"

    # Upload under home B, then discard the instance: what follows must be
    # profile-scoped persistence on disk, not instance-local state.
    bind_home(monkeypatch, home_b)
    record = FilesStore().upload(
        filename="secret.txt", data=b"for b only", mime_type="text/plain"
    )

    # Reopen fresh instances, each bound to its own home.
    bind_home(monkeypatch, home_b)
    reopened_b = FilesStore()
    bind_home(monkeypatch, home_a)
    reopened_a = FilesStore()

    bind_home(monkeypatch, home_b)
    assert reopened_b.read(record["id"]) == b"for b only"
    assert reopened_b.get(record["id"])["filename"] == "secret.txt"

    bind_home(monkeypatch, home_a)
    assert reopened_a.get(record["id"]) is None
    assert reopened_a.read(record["id"]) is None
    assert reopened_a.delete(record["id"]) is False

    # The refused delete must not have removed B's copy.
    bind_home(monkeypatch, home_b)
    assert reopened_b.read(record["id"]) == b"for b only"


@pytest.mark.platforms("posix")
def test_upload_permission_owner_only(store, tmp_path):
    record = store.upload(
        filename="private.txt", data=b"owner only", mime_type="text/plain"
    )
    root = tmp_path / "files"
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE((root / record["id"]).stat().st_mode) == 0o600
    assert stat.S_IMODE((root / "index.json").stat().st_mode) == 0o600


def test_upload_file_records_prepared_temp_file(store, tmp_path):
    data = b"spooled upload bytes"
    spool = tmp_path / "incoming.bin"
    spool.write_bytes(data)

    record = store.upload_file(
        spool, "prepared.txt", "text/plain",
        size=len(data), sha256=hashlib.sha256(data).hexdigest(),
    )

    assert record["id"].startswith("file_")
    assert record["filename"] == "prepared.txt"
    assert record["mime_type"] == "text/plain"
    assert record["size"] == len(data)
    assert record["sha256"] == hashlib.sha256(data).hexdigest()
    assert record["created_at"]
    # Moved, not copied: the spool path is gone and the payload is persisted.
    assert not spool.exists()
    assert store.read(record["id"]) == data
    assert any(entry["id"] == record["id"] for entry in store.list_files())


def test_upload_file_default_mime_type_is_empty(store, tmp_path):
    data = b"no mime"
    spool = tmp_path / "incoming2.bin"
    spool.write_bytes(data)
    record = store.upload_file(
        spool, "raw.bin", size=len(data), sha256=hashlib.sha256(data).hexdigest(),
    )
    assert record["mime_type"] == ""
    assert store.read(record["id"]) == data


def test_upload_succeeds_under_managed_install(store, monkeypatch):
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: True)
    record = store.upload(
        filename="managed.txt", data=b"managed ok", mime_type="text/plain"
    )
    assert store.read(record["id"]) == b"managed ok"


def _write_index(home, payload):
    root = home / "files"
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(payload, encoding="utf-8")


@pytest.mark.parametrize("record", [
    pytest.param({
        "id": "", "filename": "a.txt", "mime_type": "text/plain",
        "size": 3, "created_at": "2026-12-31T12:00:00+00:00",
    }, id="empty_id"),
    pytest.param({
        "id": "file_neg", "filename": "a.txt", "mime_type": "text/plain",
        "size": -1, "created_at": "2026-12-31T12:00:00+00:00",
    }, id="negative_size"),
])
def test_corrupt_index_invalid_record_raises_value_error(store, tmp_path, record):
    _write_index(tmp_path, json.dumps([record]))
    with pytest.raises(ValueError, match="corrupt files index"):
        store.list_files()


def test_deeply_nested_corrupt_index_raises_value_error(store, tmp_path):
    _write_index(tmp_path, "[" * 100_000 + "]" * 100_000)
    with pytest.raises(ValueError, match="corrupt files index"):
        store.list_files()
