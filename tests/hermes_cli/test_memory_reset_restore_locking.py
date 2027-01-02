"""A memory save in progress finishes before a reset or a restore, which then wins.

A save re-reads the file under the store's lock and writes the whole file back. A reset or restore that did
not take the lock landed in between, and the save put its older copy back.
"""

import threading
import zipfile
from argparse import Namespace

import pytest

from tools import memory_tool_store
from tools.memory_tool_store import MemoryStore


@pytest.fixture
def home(tmp_path, monkeypatch):
    import hermes_cli.gateway as gateway_mod
    import hermes_cli.gateway_setup_service as service_setup
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    # run_import may start a gateway service after a restore; never the host's.
    monkeypatch.setattr(service_setup, "ensure_gateway_service", lambda **kw: False)
    monkeypatch.setattr(gateway_mod, "_is_service_running", lambda: False)
    (tmp_path / ".hermes" / "memories").mkdir(parents=True)
    return tmp_path / ".hermes"


def _cli_reset(home):
    from hermes_cli.main_agent_cmds import _cmd_memory_reset
    _cmd_memory_reset(Namespace(target="memory", yes=True))


def _dashboard_reset(home):
    import asyncio
    from hermes_cli.web_routers.ops import MemoryReset, reset_memory
    asyncio.run(reset_memory(MemoryReset(target="memory"), profile="default"))


def _restore(home):
    from hermes_cli.backup import run_import
    archive = home.parent / "backup.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("memories/MEMORY.md.lock", "")  # older backups hold it, ahead of the file
        zf.writestr("memories/MEMORY.md", "restored")
        zf.writestr("config.yaml", "{}\n")
    run_import(Namespace(zipfile=str(archive), force=True))


def _keep_host_restore(home):
    from hermes_cli.backup import run_import
    archive = home.parent / "backup.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("config.yaml", "{}\n")  # no memory in it, so the import removes the file
    run_import(Namespace(zipfile=str(archive), force=True, keep_host=True))


@pytest.mark.parametrize("writer, left", [
    (_cli_reset, []), (_dashboard_reset, []), (_restore, ["restored"]), (_keep_host_restore, [])])
def test_a_save_in_progress_never_undoes_a_reset_or_restore(home, monkeypatch, writer, left):
    path = home / "memories" / "MEMORY.md"
    store = MemoryStore()
    store.load_from_disk()
    assert store.add("memory", "entry A")["success"]

    save_has_read, finish_save, writer_done, waited = (threading.Event() for _ in range(4))
    write_file, file_lock = MemoryStore._write_file, MemoryStore._file_lock

    def paused_write(*args, **kwargs):
        save_has_read.set()
        assert finish_save.wait(30)
        write_file(*args, **kwargs)

    def seen_lock(lock_path):
        if threading.current_thread() is not saver:
            waited.set()
        return file_lock(lock_path)

    monkeypatch.setattr(MemoryStore, "_write_file", staticmethod(paused_write))
    monkeypatch.setattr(MemoryStore, "_file_lock", staticmethod(seen_lock))
    saver = threading.Thread(target=store.add, args=("memory", "entry B"))
    saver.start()
    assert save_has_read.wait(30)

    def run_writer():
        writer(home)
        writer_done.set()

    other = threading.Thread(target=run_writer)
    other.start()
    while not (waited.is_set() or writer_done.is_set()):
        waited.wait(0.05)
    finish_save.set()
    saver.join(30)
    other.join(30)

    assert writer_done.is_set() and MemoryStore._read_file(path) == left


def test_a_reset_makes_no_lock_file(home):
    """One made by a root-run reset or import would be root's alone, and every later save would fail."""
    (home / "memories" / "MEMORY.md").write_text("entry A", encoding="utf-8")
    _cli_reset(home)
    assert list((home / "memories").iterdir()) == []


def test_a_filesystem_without_locks_still_resets(home, monkeypatch):
    path = home / "memories" / "MEMORY.md"
    path.write_text("entry A", encoding="utf-8")
    path.with_name("MEMORY.md.lock").touch()
    monkeypatch.setattr(memory_tool_store.MemoryStore, "_file_lock", staticmethod(_no_lock))
    _cli_reset(home)
    assert not path.exists()


def _no_lock(path):
    raise OSError(37, "No locks available")
