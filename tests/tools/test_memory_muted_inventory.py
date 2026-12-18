"""What the memory tool tells the model about a muted entry comes from the store on disk, read
under its lock, never from this agent's in-memory copy of the entries.

Real stores against a temp memories dir, driven through ``registry.dispatch``: another store
rewriting a muted entry, a write that really fails on disk, and a mute ledger that changes
between a write's commit and its reply must not hand the model a muted entry's text.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from agent.learning_graph import memory_fingerprint
from tools.memory_tool import MemoryStore
from tools.memory_tool_store import ENTRY_DELIMITER
from tools.registry import registry


@pytest.fixture()
def mem_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    return tmp_path


def _store(mem_dir: Path, *entries: str, muted: tuple[str, ...] = ()) -> MemoryStore:
    (mem_dir / "MEMORY.md").write_text(ENTRY_DELIMITER.join(entries), encoding="utf-8")
    store = MemoryStore()
    for entry in muted:
        store.set_muted("memory", memory_fingerprint(entry), True)
    store.load_from_disk()
    return store


def _call(store: MemoryStore, **args) -> str:
    out = registry.dispatch("memory", {"target": "memory", **args}, store=store)
    return out if isinstance(out, str) else json.dumps(out)


def test_inventory_after_another_store_rewrites_a_muted_entry(mem_dir):
    secret = "walks the dog at 6am"
    agent = _store(mem_dir, secret, "likes tea", muted=(secret,))
    # Another store (a second session, /memory) rewrites the muted entry; its mute moves along.
    other = MemoryStore()
    other.load_from_disk()
    assert other.patch("memory", "6am", "7am")["success"]
    # This agent's copy still holds the original text, whose fingerprint is no longer muted.
    out = _call(agent, action="remove")
    assert "6am" not in out and "7am" not in out and "likes tea" in out
    assert json.loads(out)["muted_entries_hidden"] == 1


@pytest.mark.platforms("posix")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: -1)() == 0, reason="needs non-root permissions")
def test_failed_write_leaves_no_proposed_text_for_the_next_inventory(mem_dir):
    secret = "walks the dog at 6am"
    agent = _store(mem_dir, secret, "likes tea", muted=(secret,))
    os.chmod(mem_dir, 0o500)  # the write really fails: no temp file can be created
    try:
        failed = _call(agent, action="patch", old_text="6am", content="8am")
    finally:
        os.chmod(mem_dir, 0o700)
    assert json.loads(failed).get("success") is not True
    assert (mem_dir / "MEMORY.md").read_text(encoding="utf-8").startswith(secret)
    out = _call(agent, action="patch", content="x")  # invalid: old_text missing
    assert "8am" not in out and "6am" not in out and "likes tea" in out
    assert agent.memory_entries == [secret, "likes tea"]


def test_success_echo_is_judged_against_the_mutes_at_commit_time(mem_dir, monkeypatch):
    secret = "walks the dog at 6am"
    store = _store(mem_dir, secret, "likes tea", muted=(secret,))
    commit = MemoryStore._mutate

    def mutes_change_after_commit(self, *args, **kwargs):
        result = commit(self, *args, **kwargs)
        (mem_dir / "muted.json").write_text("{}", encoding="utf-8")  # e.g. another process' ledger edit
        return result
    monkeypatch.setattr(MemoryStore, "_mutate", mutes_change_after_commit)
    out = _call(store, action="remove", old_text="dog")
    assert json.loads(out)["success"] and "6am" not in out
