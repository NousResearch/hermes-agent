"""Large transcript reference scans stay complete, and failed scans keep archives."""

import os
import time
from pathlib import Path

import pytest

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.errors import TransientStoreError
from persistence_assembly import open_persistence, profile_scope
from tools.results import _sweep_archive_dir, referenced_archive_refs


@pytest.fixture
def busy_home(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.sessions.create(NewSession("s1", "cli"))
        store.messages.append_batch("s1", [
            NewMessage("tool", f"cache/pruned/{i}.json" if i % 2 else "display",
                       api_content=None if i % 2 else f"cache/pruned/{i}.json", tool_call_id=f"c{i}")
            for i in range(20_001)
        ])
    return tmp_path


def _old_archives(home):
    archive_dir = home / "cache" / "pruned"
    archive_dir.mkdir(parents=True)
    for name in ("0.json", "20000.json", "orphan.json"):
        path = archive_dir / name
        path.write_text("original")
        os.utime(path, (1, 1))
    return archive_dir


def test_sweep_removes_only_unreferenced_files_past_the_old_row_cap(busy_home):
    """Past 20,000 referencing rows the set is still read whole, so an orphan is swept and referenced files stay."""
    assert referenced_archive_refs(busy_home) == {f"cache/pruned/{i}.json" for i in range(20_001)}
    archive_dir = _old_archives(busy_home)
    assert _sweep_archive_dir(archive_dir, time.time() - 3600) == 1
    assert {p.name for p in archive_dir.iterdir()} == {"0.json", "20000.json"}


@pytest.mark.parametrize("failure", ["read", "oversized", "invalid_utf8", "missing"])
def test_incomplete_manifest_keeps_every_archive(tmp_path, monkeypatch, failure):
    archive_dir = _old_archives(tmp_path)
    ref = "cache/pruned/manifest-0123456789abcdef.txt"
    manifest = tmp_path / ref
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.sessions.create(NewSession("s1", "cli"))
        store.messages.append_batch("s1", [NewMessage("user", ref)])

    if failure == "read":
        manifest.write_text("cache/pruned/0.json\n", encoding="utf-8")
        read_text = Path.read_text

        def fail_manifest(path, *args, **kwargs):
            if path == manifest:
                raise OSError("temporary read failure")
            return read_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", fail_manifest)
    elif failure == "oversized":
        manifest.write_bytes(b"x" * (4 * 1024 * 1024 + 1))
    elif failure == "invalid_utf8":
        manifest.write_bytes(b"\xff")

    assert _sweep_archive_dir(archive_dir, time.time() - 3600) == 0
    assert (archive_dir / "0.json").exists()
    assert referenced_archive_refs(tmp_path) is None


@pytest.mark.parametrize("error", [TransientStoreError, OSError])
def test_mid_iteration_error_keeps_every_archive(busy_home, monkeypatch, error):
    """A read that fails part-way answers "unknown": the sweep fails closed and keeps every file."""
    from persistence.sqlite.conversation.messages import SQLiteMessageRepository

    def failing_rows(self):
        yield ("cache/pruned/0.json", None)
        raise error("synthetic read failure")

    monkeypatch.setattr(SQLiteMessageRepository, "spillover_reference_rows", failing_rows)
    archive_dir = _old_archives(busy_home)
    assert referenced_archive_refs(busy_home) is None
    assert _sweep_archive_dir(archive_dir, time.time() - 3600) == 0
    assert {p.name for p in archive_dir.iterdir()} == {"0.json", "20000.json", "orphan.json"}

def test_omitted_archives_survive_with_a_live_summary(tmp_path, monkeypatch):
    from tools.results import ARCHIVE_LIST_MAX_CHARS, archive_list_for_summary

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    refs = [f"cache/pruned/archive_{i:04d}.txt" for i in range(120)]
    folder = tmp_path / "cache/pruned"
    folder.mkdir(parents=True, exist_ok=True)
    for ref in refs:
        (tmp_path / ref).write_text(ref, encoding="utf-8")
    block = archive_list_for_summary(refs, [])
    assert len(block) <= ARCHIVE_LIST_MAX_CHARS and refs[0] not in block
    with open_persistence(profile_scope(home=tmp_path)) as store:
        store.sessions.create(NewSession("s1", "cli"))
        store.messages.append_batch("s1", [NewMessage("user", block)])
    (folder / "orphan.txt").write_text("unused", encoding="utf-8")
    for path in folder.iterdir():
        os.utime(path, (1, 1))
    removed = _sweep_archive_dir(folder, time.time() - 3600)
    assert not (folder / "orphan.txt").exists()
    assert sum((tmp_path / ref).is_file() for ref in refs) == len(refs)
    assert removed == 1
