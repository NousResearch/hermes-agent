"""Invariant: agent.compact_skill_categories merges with the posture compaction."""

from agent.coding_context import coding_compact_skill_categories


def test_config_categories_are_always_compacted():
    result = coding_compact_skill_categories(
        config={"agent": {"compact_skill_categories": ["media", "gaming-research"]}})
    assert {"media", "gaming-research"} <= set(result)


def test_merge_is_additive_to_posture():
    base = coding_compact_skill_categories(config={"agent": {}})
    merged = coding_compact_skill_categories(
        config={"agent": {"compact_skill_categories": ["media"]}})
    assert set(base) <= set(merged)
    assert "media" in merged


def test_malformed_config_value_is_ignored_not_exploded():
    for bad in (None, "media", 5):
        assert coding_compact_skill_categories(
            config={"agent": {"compact_skill_categories": bad}}) == frozenset()
