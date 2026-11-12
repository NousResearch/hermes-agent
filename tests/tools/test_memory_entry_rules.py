"""Write-time quality rules for the built-in memory store.

Three rules, enforced on EVERY write path (single add / replace / patch / remove and
the ``operations[]`` batch), so the agent, the ``/memory`` surface, the gateway and the
approval replay all apply the same ones:

1. per-entry character cap    — one entry may not eat a slice of the whole budget
2. per-entry character floor  — a trivial entry is refused with an actionable message
3. protected entries          — an entry matching a configured pattern cannot be edited or removed

The policy is passed into MemoryStore (config.yaml is the policy surface); the store's
own defaults impose nothing, so a caller that does not opt in keeps the old behaviour.
"""

import pytest

from tools.memory_tool import MemoryStore


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """Store with an explicit policy: 120-char cap, 15-char floor, one protected phrase."""
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    s = MemoryStore(
        memory_char_limit=500,
        user_char_limit=300,
        max_entry_chars=120,
        min_entry_chars=15,
        protected_patterns=("never delete",),
    )
    s.load_from_disk()
    return s


def _long(n: int = 130) -> str:
    return "x" * n


def _ok() -> str:
    return "a durable fact worth keeping"


class TestEntryLengthRules:
    def test_add_accepts_an_entry_within_bounds(self, store):
        assert store.add("memory", _ok())["success"] is True
        assert store._entries_for("memory") == [_ok()]

    def test_add_refuses_an_entry_over_the_cap(self, store):
        result = store.add("memory", _long())
        assert result["success"] is False
        assert "too long" in result["error"].lower()
        assert "120" in result["error"]
        assert store._entries_for("memory") == []

    def test_add_refuses_a_trivial_entry(self, store):
        result = store.add("memory", "ok")
        assert result["success"] is False
        assert "too short" in result["error"].lower()
        assert "15" in result["error"]
        assert store._entries_for("memory") == []

    def test_replace_refuses_over_long_new_content_and_keeps_the_old_entry(self, store):
        store.add("memory", _ok())
        result = store.replace("memory", _ok(), _long())
        assert result["success"] is False
        assert "too long" in result["error"].lower()
        assert store._entries_for("memory") == [_ok()]

    def test_patch_result_over_the_cap_is_refused(self, store):
        store.add("memory", _ok())
        result = store.patch("memory", "durable", _long())
        assert result["success"] is False
        assert "too long" in result["error"].lower()
        assert store._entries_for("memory") == [_ok()]

    def test_patch_may_shorten_an_already_oversized_entry(self, tmp_path, monkeypatch):
        """An entry written before the cap existed must still be repairable: a patch that
        makes it SHORTER is allowed even if the result is still over the cap."""
        monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
        # 200 chars with ONE unique span, so the patch has exactly one anchor to hit.
        (tmp_path / "MEMORY.md").write_text("x" * 99 + "UNIQUE" + "x" * 95, encoding="utf-8")
        s = MemoryStore(memory_char_limit=500, max_entry_chars=120, min_entry_chars=15)
        s.load_from_disk()
        # The unique span (6 chars) shrinks to 2: the entry goes from 200 to 196 chars --
        # still over the 120 cap, but shorter, so the repair is allowed.
        result = s.patch("memory", "UNIQUE", "UU")
        assert result["success"] is True
        assert s._entries_for("memory") == ["x" * 99 + "UU" + "x" * 95]

    def test_zero_limits_disable_the_rules(self, tmp_path, monkeypatch):
        monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
        s = MemoryStore(memory_char_limit=5000, max_entry_chars=0, min_entry_chars=0)
        s.load_from_disk()
        assert s.add("memory", "ok")["success"] is True
        assert s.add("memory", _long(2000))["success"] is True


class TestProtectedEntries:
    def test_remove_of_a_protected_entry_is_refused(self, store):
        entry = "never delete the skill archive"
        store.add("memory", entry)
        result = store.remove("memory", entry)
        assert result["success"] is False
        assert "protected" in result["error"].lower()
        assert store._entries_for("memory") == [entry]

    def test_replace_of_a_protected_entry_is_refused(self, store):
        entry = "never delete the skill archive"
        store.add("memory", entry)
        result = store.replace("memory", entry, _ok())
        assert result["success"] is False
        assert "protected" in result["error"].lower()
        assert store._entries_for("memory") == [entry]

    def test_patch_of_a_protected_entry_is_refused(self, store):
        entry = "never delete the skill archive"
        store.add("memory", entry)
        result = store.patch("memory", "skill archive", "skill vault")
        assert result["success"] is False
        assert "protected" in result["error"].lower()
        assert store._entries_for("memory") == [entry]

    def test_protection_matching_is_case_insensitive(self, store):
        entry = "NEVER DELETE the skill archive"
        store.add("memory", entry)
        result = store.remove("memory", entry)
        assert result["success"] is False
        assert "protected" in result["error"].lower()

    def test_unprotected_entries_are_unaffected(self, store):
        store.add("memory", _ok())
        assert store.remove("memory", _ok())["success"] is True
        assert store._entries_for("memory") == []


class TestBatchEntryRules:
    def test_batch_with_an_over_long_add_aborts_every_operation(self, store):
        store.add("memory", _ok())
        result = store.apply_batch("memory", [
            {"action": "add", "content": _long()},
            {"action": "add", "content": "another durable fact"},
        ])
        assert result["success"] is False
        assert "too long" in result["error"].lower()
        assert store._entries_for("memory") == [_ok()]

    def test_batch_with_an_over_long_replace_aborts_every_operation(self, store):
        store.add("memory", _ok())
        result = store.apply_batch("memory", [
            {"action": "replace", "old_text": _ok(), "content": _long()},
        ])
        assert result["success"] is False
        assert "too long" in result["error"].lower()
        assert store._entries_for("memory") == [_ok()]

    def test_batch_that_removes_a_protected_entry_aborts_every_operation(self, store):
        protected = "never delete the skill archive"
        store.add("memory", protected)
        store.add("memory", _ok())
        result = store.apply_batch("memory", [
            {"action": "remove", "old_text": protected},
            {"action": "remove", "old_text": _ok()},
        ])
        assert result["success"] is False
        assert "protected" in result["error"].lower()
        assert store._entries_for("memory") == [protected, _ok()]


class TestConfigWiring:
    def test_load_on_disk_store_reads_the_policy_from_config(self, tmp_path, monkeypatch):
        monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
        monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"memory": {
            "memory_char_limit": 500,
            "user_char_limit": 300,
            "max_entry_chars": 456,
            "min_entry_chars": 17,
            "protected_patterns": ["keep this"],
        }})
        from tools.memory_tool import load_on_disk_store
        store = load_on_disk_store()
        assert store.max_entry_chars == 456
        assert store.min_entry_chars == 17
        assert store.protected_patterns == ("keep this",)
