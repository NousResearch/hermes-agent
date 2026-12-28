"""Migration 62→63: a saved old paste limit follows the larger default; any other saved value is the user's."""
import pytest

from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.config_migrations import plan_migrations

LINES, FALLBACK, CHARS = "paste_collapse_threshold", "paste_collapse_threshold_fallback", "paste_collapse_char_threshold"


@pytest.mark.parametrize("saved, expected", [
    ({LINES: 5, FALLBACK: 5, CHARS: 2000}, {LINES: 50, FALLBACK: 50, CHARS: 10_000}),
    ({LINES: 5, FALLBACK: 0, CHARS: 2000}, {LINES: 50, FALLBACK: 0, CHARS: 10_000}),
    ({LINES: 12, FALLBACK: 5, CHARS: 0}, {LINES: 12, FALLBACK: 50, CHARS: 0}),
    ({}, {}),
], ids=["old-defaults", "one-turned-off", "custom-kept", "nothing-saved"])
def test_only_a_saved_old_default_moves_and_only_once(saved, expected):
    doc = {"_config_version": 62, **saved}
    migrated = plan_migrations(doc, 62, target_ver=63).document
    assert {k: v for k, v in migrated.items() if k.startswith("paste_")} == expected
    assert all(DEFAULT_CONFIG[k] == v for k, v in expected.items() if saved[k] in (5, 2000))
    # 5 / 2000 set again after the upgrade is a choice.
    assert plan_migrations(doc, 63, target_ver=63).document == doc
