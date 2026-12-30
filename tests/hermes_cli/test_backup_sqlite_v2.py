"""Backup of a sqlite-v2 store: the snapshot size cap counts all of its files."""

import json
import sqlite3

import pytest

from tests.hermes_cli.test_backup import _advance_backup_clock, _no_real_gateway_service  # the second is autouse


@pytest.fixture
def hermes_home(tmp_path):
    """A home holding a config and a small real ``state.db``."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  provider: openrouter\n")
    conn = sqlite3.connect(str(home / "state.db"))
    conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, data TEXT)")
    conn.execute("INSERT INTO sessions VALUES ('s1', 'hello world')")
    conn.commit()
    conn.close()
    return home


@pytest.mark.parametrize("extra", ["payloads.db", "projections.db"])
def test_the_size_cap_counts_every_file_of_the_session_store(hermes_home, extra):
    from hermes_cli.backup import create_quick_snapshot

    cap = (hermes_home / "state.db").stat().st_size + 1024
    kept = create_quick_snapshot(label="small", hermes_home=hermes_home, max_file_size=cap)
    assert (hermes_home / "state-snapshots" / kept / "state.db").exists()
    (hermes_home / extra).write_bytes(b"x" * 2048)
    _advance_backup_clock()
    skipped = create_quick_snapshot(label="large", hermes_home=hermes_home, max_file_size=cap)
    folder = hermes_home / "state-snapshots" / skipped
    assert not (folder / "state.db").exists()
    assert json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["oversized_skipped"] == ["state.db"]
