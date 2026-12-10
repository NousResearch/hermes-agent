"""Tests for the append-only memory audit ledger (tools/memory_ledger.py).

The ledger mirrors every successful MemoryStore write to
``<memories>/.memory_ledger.jsonl``; it is telemetry and must never gate or break a
memory write. Tests isolate both the store and the ledger under tmp_path by
monkeypatching ``tools.memory_tool.get_memory_dir`` (the same seam the entry-rules
tests use), and disable the real config read so defaults apply deterministically.
"""

import json

import pytest

from tools import memory_ledger
from tools.memory_tool import MemoryStore


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Isolated memories dir + deterministic config (ledger on, 2 MiB cap)."""
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    monkeypatch.setattr(memory_ledger, "_cfg", lambda key, default: default)
    store = MemoryStore(memory_char_limit=500, user_char_limit=300)
    store.load_from_disk()
    return tmp_path, store


def _ledger_rows(tmp_path):
    path = tmp_path / memory_ledger.LEDGER_FILENAME
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class TestLedgerWrites:
    def test_add_writes_one_ledger_row_with_diff(self, env):
        tmp_path, store = env
        result = store.add("memory", "a durable fact worth keeping")
        assert result["success"] is True
        rows = _ledger_rows(tmp_path)
        assert len(rows) == 1
        row = rows[0]
        assert row["target"] == "memory"
        assert row["action"] == "add"
        assert row["actor"] in memory_ledger._VALID_ACTORS
        assert row["before"]["count"] == 0 and row["after"]["count"] == 1
        assert row["changed"] == [{"op": "added", "index": 0, "after": "a durable fact worth keeping"}]
        assert row["id"] and row["ts"]

    def test_remove_and_replace_and_patch_and_batch_are_tagged(self, env):
        tmp_path, store = env
        store.add("memory", "entry one to keep around")
        store.add("memory", "entry two to keep around")
        store.replace("memory", "entry one", "entry one rewritten durably")
        store.patch("memory", "rewritten", "patched")
        store.remove("memory", "entry two")
        store.apply_batch("memory", [{"action": "add", "content": "batch added fact here"}])
        actions = [r["action"] for r in _ledger_rows(tmp_path)]
        assert actions == ["add", "add", "replace", "patch", "remove", "batch"]

    def test_failed_write_writes_no_ledger_row(self, env):
        tmp_path, store = env
        # Over the 500-char limit -> refusal, no persist, no ledger row.
        result = store.add("memory", "x" * 600)
        assert result["success"] is False
        assert _ledger_rows(tmp_path) == []

    def test_ledger_failure_never_breaks_the_memory_write(self, env, monkeypatch):
        tmp_path, store = env
        def boom(**kwargs):
            raise RuntimeError("ledger disk full")
        monkeypatch.setattr(memory_ledger, "append_entry", boom)
        # The store imports append_entry lazily inside _mutate; patch the module
        # attribute the lazy import resolves to.
        import tools.memory_tool_store as mts
        monkeypatch.setitem(mts.__dict__, "append_entry", None)  # ensure lazy path used
        # Force the lazy import to hit our patched module attribute instead:
        monkeypatch.setattr("tools.memory_ledger.append_entry", boom, raising=False)
        result = store.add("memory", "still works even if ledger breaks")
        assert result["success"] is True
        assert (tmp_path / "MEMORY.md").read_text(encoding="utf-8").count("still works") == 1

    def test_ledger_disabled_writes_nothing(self, env, monkeypatch):
        tmp_path, store = env
        monkeypatch.setattr(memory_ledger, "_cfg", lambda key, default: False if key == "ledger" else default)
        result = store.add("memory", "a fact written with ledger off")
        assert result["success"] is True
        assert _ledger_rows(tmp_path) == []


class TestLedgerReadAndTrim:
    def test_read_entries_filters_and_limit(self, env):
        _tmp_path, store = env
        store.add("memory", "first durable fact here")
        store.add("user", "second durable fact here")
        store.remove("memory", "first durable")
        rows = memory_ledger.read_entries()
        assert [r["action"] for r in rows] == ["add", "add", "remove"]
        assert [r["target"] for r in memory_ledger.read_entries(target="user")] == ["user"]
        assert [r["action"] for r in memory_ledger.read_entries(action="remove")] == ["remove"]
        assert len(memory_ledger.read_entries(limit=2)) == 2

    def test_missing_ledger_reads_as_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
        assert memory_ledger.read_entries() == []
        assert memory_ledger.format_entries([]) == "(memory ledger is empty)"

    def test_maintain_size_trims_oldest_down_to_low_water(self, env, monkeypatch):
        tmp_path, _store = env
        # Roomy store so all 12 adds succeed (the shared fixture caps memory at 500 chars).
        store = MemoryStore(memory_char_limit=5000, user_char_limit=5000)
        store.load_from_disk()
        # Tiny ledger cap so the sweep triggers immediately.
        monkeypatch.setattr(memory_ledger, "_cfg",
                            lambda key, default: 400 if key == "ledger_max_bytes" else default)
        for i in range(12):
            r = store.add("memory", f"durable fact number {i:02d} padded to some length")
            assert r["success"] is True, r
        path = tmp_path / memory_ledger.LEDGER_FILENAME
        size = path.stat().st_size
        rows = _ledger_rows(tmp_path)
        assert 0 < size <= 400 + 4096  # trimmed to ~low water plus at most one oversized row
        assert 1 <= len(rows) < 12  # oldest rows were dropped, newest kept
        assert rows[-1]["after"]["count"] == 12  # newest row intact

    def test_format_entries_verbose_shows_changed_text(self, env):
        _tmp_path, store = env
        store.add("memory", "a visible durable fact")
        out = memory_ledger.format_entries(memory_ledger.read_entries(), verbose=True)
        assert "memory/add" in out
        assert "+ [0] a visible durable fact" in out
