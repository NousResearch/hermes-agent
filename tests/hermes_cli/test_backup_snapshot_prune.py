"""Quick snapshot pruning when ``max_file_size`` skips oversized databases (#68805 follow-up)."""

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import pytest

import hermes_cli.backup as backup_mod
from hermes_cli.backup import create_quick_snapshot, list_quick_snapshots


@pytest.fixture
def advance_backup_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    """Skew ``hermes_cli.backup.datetime.now`` forward without sleeping (1s snapshot IDs)."""
    offset = timedelta(0)

    class _ShimDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + offset

    monkeypatch.setattr(backup_mod, "datetime", _ShimDatetime)

    def _advance(seconds: float = 1.1) -> None:
        nonlocal offset
        offset += timedelta(seconds=seconds)

    return _advance


class TestQuickSnapshot:
    @pytest.fixture
    def hermes_home(self, tmp_path: Path) -> Path:
        """Create a fake HERMES_HOME with critical state files and a SQLite DB >1024 bytes."""
        home = tmp_path / ".hermes"
        home.mkdir()
        (home / "config.yaml").write_text("model:\n  provider: openrouter\n", encoding="utf-8")
        (home / ".env").write_text("OPENROUTER_API_KEY=test-key-123\n", encoding="utf-8")
        (home / "auth.json").write_text('{"providers": {}}\n', encoding="utf-8")
        (home / "channel_aliases.json").write_text(
            '{"whatsapp": {"120363408391911677@g.us": "general"}}\n',
            encoding="utf-8",
        )
        (home / "cron").mkdir()
        (home / "cron" / "jobs.json").write_text('{"jobs": []}\n', encoding="utf-8")

        db_path = home / "state.db"
        with closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, data TEXT)")
            conn.execute("INSERT INTO sessions VALUES ('s1', 'hello world')")
            conn.commit()
        return home

    def test_oversized_db_prunes_older_oversized_pre_update_snapshots(
        self, hermes_home: Path, advance_backup_clock: Callable[[float], None], capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Repeated pre-update snapshots that all skip an oversized state.db
        must still prune older equally-incomplete snapshots beyond ``keep``."""
        ids: list[str] = []
        for _ in range(5):
            advance_backup_clock(1.1)
            sid = create_quick_snapshot(
                label="pre-update", hermes_home=hermes_home, max_file_size=1024, keep=2
            )
            assert sid is not None
            ids.append(sid)

        out = capsys.readouterr().out
        assert "skipping state.db" in out.lower()

        snap_ids = {s["id"] for s in list_quick_snapshots(limit=100, hermes_home=hermes_home)}
        assert snap_ids == {ids[3], ids[4]}, (
            f"Expected only newest keep=2 pre-update snapshots {ids[3:]}, got {sorted(snap_ids)}"
        )

    def test_oversized_db_prunes_older_oversized_while_preserving_complete_copy(
        self, hermes_home: Path, advance_backup_clock: Callable[[float], None]
    ) -> None:
        """When one older complete snapshot holds state.db and multiple newer
        pre-update snapshots skip state.db for size, pruning keeps the newest
        ``keep`` pre-update snapshots PLUS the newest complete recovery copy,
        evicting only superseded incomplete snapshots."""
        complete_id = create_quick_snapshot(label="complete", hermes_home=hermes_home)
        assert complete_id is not None

        pre_ids: list[str] = []
        for _ in range(4):
            advance_backup_clock(1.1)
            sid = create_quick_snapshot(
                label="pre-update", hermes_home=hermes_home, max_file_size=1024, keep=2
            )
            assert sid is not None
            pre_ids.append(sid)

        snap_ids = {s["id"] for s in list_quick_snapshots(limit=100, hermes_home=hermes_home)}
        assert snap_ids == {complete_id, pre_ids[2], pre_ids[3]}
