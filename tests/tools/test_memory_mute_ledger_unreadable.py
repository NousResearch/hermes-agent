"""An unreadable mute ledger fails closed: muted entries never reach the model and the ledger survives.

Real ``memory_tool`` calls against a temp memories dir whose ``muted.json`` exists but cannot be
read (mode 000) or parsed (corrupt bytes). Treating it as "nothing muted" leaked muted entries into
the prompt and tool results and let the next mute change overwrite every mute the user had set.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from agent.learning_graph import memory_fingerprint
from tools.memory_tool import MemoryStore, memory_tool
from tools.memory_tool_store import ENTRY_DELIMITER, MuteLedgerUnreadable

SECRET = "walks the dog at dawn"
OTHER = "likes tea"


@pytest.fixture()
def mem_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    return tmp_path


def _break(ledger: Path, how: str) -> None:
    if how == "corrupt":
        ledger.write_bytes(b'{"memory": ["trunc')
    else:
        if sys.platform == "win32" or os.geteuid() == 0:
            pytest.skip("mode 000 is not enforced here")
        ledger.chmod(0)


@pytest.fixture(params=["corrupt", "mode000"])
def broken(request, mem_dir):
    (mem_dir / "MEMORY.md").write_text(ENTRY_DELIMITER.join([SECRET, OTHER]), encoding="utf-8")
    MemoryStore().set_muted("memory", memory_fingerprint(SECRET), True)
    ledger = mem_dir / "muted.json"
    good = ledger.read_bytes()
    _break(ledger, request.param)
    yield ledger, good
    ledger.chmod(0o600)


def test_unreadable_ledger_keeps_every_entry_away_from_the_model(mem_dir, broken):
    store = MemoryStore(memory_char_limit=len(SECRET) + len(OTHER) + 5)
    store.load_from_disk()  # startup must not crash
    assert store.format_for_system_prompt("memory") is None

    outputs = [
        memory_tool(action="add", target="memory", content="x" * 40, store=store),  # over budget
        memory_tool(action="patch", target="memory", old_text="dog", content="cat", store=store),
        memory_tool(action="remove", target="memory", old_text="dawn", store=store),
        memory_tool(action="patch", target="memory", content="cat", store=store),  # missing old_text
    ]
    for out in outputs:
        assert SECRET not in out and "dog" not in out, out
        assert json.loads(out)["success"] is False
    assert (mem_dir / "MEMORY.md").read_text(encoding="utf-8") == ENTRY_DELIMITER.join([SECRET, OTHER])


def test_unreadable_ledger_is_never_overwritten_and_recovers_intact(mem_dir, broken):
    ledger, good = broken
    damaged = (ledger.stat().st_mode, ledger.stat().st_mtime_ns, ledger.stat().st_ino)
    store = MemoryStore()
    with pytest.raises(MuteLedgerUnreadable):
        store.set_muted("memory", memory_fingerprint(OTHER), True)
    assert store.patch("memory", "dog", "cat")["success"] is False
    assert (ledger.stat().st_mode, ledger.stat().st_mtime_ns, ledger.stat().st_ino) == damaged

    ledger.chmod(0o600)
    ledger.write_bytes(good)  # the user repairs it
    assert store.patch("memory", "dog", "cat")["success"] is True
    fresh = MemoryStore()
    fresh.load_from_disk()
    snap = fresh.format_for_system_prompt("memory") or ""
    assert "walks the cat" not in snap and OTHER in snap
