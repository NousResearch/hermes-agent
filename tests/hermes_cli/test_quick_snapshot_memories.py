"""Quick snapshots must include profile memories/ (#12238)."""

from pathlib import Path

from hermes_cli.backup import create_quick_snapshot, restore_quick_snapshot


def _minimal_home(tmp_path: Path) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("model:\n  default: test\n", encoding="utf-8")
    return home


def test_quick_snapshot_includes_memories(tmp_path) -> None:
    home = _minimal_home(tmp_path)
    mem_dir = home / "memories"
    mem_dir.mkdir()
    (mem_dir / "MEMORY.md").write_text("# memory\n", encoding="utf-8")
    (mem_dir / "USER.md").write_text("# user\n", encoding="utf-8")

    snap_id = create_quick_snapshot(hermes_home=home)
    assert snap_id is not None

    snap = home / "state-snapshots" / snap_id
    assert (snap / "memories" / "MEMORY.md").read_text(encoding="utf-8") == "# memory\n"
    assert (snap / "memories" / "USER.md").read_text(encoding="utf-8") == "# user\n"


def test_quick_snapshot_restore_memories(tmp_path) -> None:
    home = _minimal_home(tmp_path)
    mem_dir = home / "memories"
    mem_dir.mkdir()
    (mem_dir / "MEMORY.md").write_text("before upgrade\n", encoding="utf-8")

    snap_id = create_quick_snapshot(hermes_home=home)
    assert snap_id is not None

    (mem_dir / "MEMORY.md").write_text("wiped\n", encoding="utf-8")
    assert restore_quick_snapshot(snap_id, hermes_home=home) is True
    assert (mem_dir / "MEMORY.md").read_text(encoding="utf-8") == "before upgrade\n"


def test_quick_snapshot_ok_when_memories_missing(tmp_path) -> None:
    home = _minimal_home(tmp_path)
    snap_id = create_quick_snapshot(hermes_home=home)
    assert snap_id is not None
    assert not (home / "memories").exists()
