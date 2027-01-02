"""Matrix's crypto pool follows the shared SQLite policy (related to #165092)."""

import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from plugins.platforms.matrix import adapter as matrix_adapter
from tests.gateway.test_matrix import _make_adapter, _make_fake_mautrix


def _sqlite_pool(db_path, db_args):
    """File-backed stand-in for mautrix's default-WAL connection initialization."""
    commands = (db_args or {}).get("init_commands", [])
    if not any("journal_mode" in command for command in commands):
        commands = [*commands, "PRAGMA journal_mode = WAL"]
    if not any("synchronous" in command for command in commands) and "PRAGMA journal_mode = WAL" in commands:
        commands = [*commands, "PRAGMA synchronous = NORMAL"]
    with closing(sqlite3.connect(db_path)) as conn:
        for command in commands:
            conn.execute(command)
        conn.execute("CREATE TABLE IF NOT EXISTS messages (body TEXT)")
        conn.execute("INSERT INTO messages VALUES ('preserved')")
        conn.commit()
        synchronous = conn.execute("PRAGMA synchronous").fetchone()[0]
    return MagicMock(start=AsyncMock(), stop=AsyncMock(), synchronous=synchronous)


async def _start_crypto_pool(monkeypatch):
    adapter = _make_adapter()
    adapter._resolve_store_dir().mkdir(parents=True, exist_ok=True)
    adapter._encryption = True
    monkeypatch.setattr(matrix_adapter, "_check_e2ee_deps", lambda: True)
    monkeypatch.setattr(adapter, "_reset_crypto_store_if_device_changed", AsyncMock(return_value=False))
    monkeypatch.setattr(adapter, "_migrate_legacy_crypto_pickle", AsyncMock(return_value=True))
    monkeypatch.setattr(adapter, "_verify_device_keys_on_server", AsyncMock(return_value=True))
    monkeypatch.setattr(adapter, "_verify_or_bootstrap_cross_signing", AsyncMock())
    modules = _make_fake_mautrix()

    def create(url, upgrade_table=None, db_args=None):
        return _sqlite_pool(url.removeprefix("sqlite:///"), db_args)

    modules["mautrix.util.async_db"].Database.create = create
    modules["mautrix.crypto"].OlmMachine = MagicMock(return_value=MagicMock(load=AsyncMock(), share_keys=AsyncMock()))
    with patch.dict("sys.modules", modules):
        assert await adapter._connect_setup_e2ee(MagicMock(), MagicMock(), MagicMock())
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("setting,expected", [
    ("delete", "delete"), ("wal", "wal"), (None, "wal"), ("invalid", "wal"),
])
async def test_crypto_pool_honors_configured_journal_mode(tmp_path, monkeypatch, setting, expected):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    if setting is not None:
        (tmp_path / "config.yaml").write_text(f"database:\n  journal_mode: {setting}\n", encoding="utf-8")
    if expected == "wal":
        monkeypatch.setattr(
            "plugins.platforms.matrix.crypto_store.apply_wal_with_fallback",
            MagicMock(side_effect=AssertionError("default WAL path must keep mautrix initialization")),
        )
    adapter = await _start_crypto_pool(monkeypatch)
    assert adapter._crypto_db.synchronous == (2 if expected == "delete" else 1)
    with closing(sqlite3.connect(adapter._crypto_db_path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == expected
        assert conn.execute("SELECT body FROM messages").fetchone()[0] == "preserved"


@pytest.mark.asyncio
async def test_configured_delete_does_not_live_downgrade_existing_wal(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("database:\n  journal_mode: delete\n", encoding="utf-8")
    adapter = _make_adapter()
    adapter._resolve_store_dir().mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(adapter._crypto_db_path)) as writer:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("CREATE TABLE retained (value TEXT)")
        writer.execute("INSERT INTO retained VALUES ('keep me')")
        writer.commit()
        adapter = await _start_crypto_pool(monkeypatch)
        assert adapter._crypto_db.synchronous == 1
        assert writer.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert writer.execute("SELECT value FROM retained").fetchone()[0] == "keep me"
    with closing(sqlite3.connect(adapter._crypto_db_path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert "keeping WAL" in caplog.text or "leaving WAL" in caplog.text
