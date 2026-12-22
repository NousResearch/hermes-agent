"""Tests for incremental typed config section schemas (#151791 Step 7)."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from hermes_cli import resource_limits, terminal_breadcrumbs
from hermes_cli.config import validate_config_structure
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.config_schema import (
    AttachmentsSection,
    DatabaseSection,
    FallbackSection,
    RuntimeSection,
    SessionSection,
    validate_registered_sections,
)
import sqlite_support


def test_registered_sections_match_default_config_exactly():
    """Every Wave-1 SectionSchema is the single owner of its DEFAULT_CONFIG block."""
    expected = {
        ("fallback", FallbackSection): {"min_switch_reset_seconds": 0, "rate_limit_backoff_max_seconds": 14400},
        ("database", DatabaseSection): {
            "journal_mode": "wal",
            "wal_autocheckpoint": None,
            "journal_size_limit": None,
        },
        ("runtime", RuntimeSection): {"nofile_soft_limit": 4096, "malloc_arena_max": 4, "disk_reserve_mb": 16},
        ("session", SessionSection): {"terminal_continue": True},
        ("attachments", AttachmentsSection): {"storage": "hermes-home"},
    }
    for (key, schema_cls), expected_defaults in expected.items():
        assert schema_cls.defaults() == expected_defaults
        assert DEFAULT_CONFIG[key] == expected_defaults


@pytest.mark.parametrize("value", [0, 1, 2**31 - 1])
def test_fallback_backoff_cap_bounds(value):
    section = FallbackSection.parse({"rate_limit_backoff_max_seconds": value})
    assert section.rate_limit_backoff_max_seconds == value
    assert not section.problems


@pytest.mark.parametrize("value", [-1, True, 0.5, float("inf"), float("nan"), 2**31, "invalid"])
def test_invalid_fallback_backoff_cap_uses_default(value):
    section = FallbackSection.parse({"rate_limit_backoff_max_seconds": value})
    assert section.rate_limit_backoff_max_seconds == 14400
    assert section.problems[0].path == "fallback.rate_limit_backoff_max_seconds"


def test_parse_valid_coercions_and_nullable_false_as_none():
    """Valid YAML forms coerce cleanly with zero SchemaProblems."""
    db = DatabaseSection.parse(
        {"journal_mode": " DELETE ", "wal_autocheckpoint": "2000", "journal_size_limit": -5}
    )
    assert db.journal_mode == "delete"
    assert db.wal_autocheckpoint == 2000
    assert db.journal_size_limit == -5
    assert db.problems == ()

    # Fractional reset seconds are valid floats.
    fb = FallbackSection.parse({"min_switch_reset_seconds": 1.5})
    assert fb.min_switch_reset_seconds == 1.5
    assert fb.problems == ()

    # Runtime fields accept false and null as explicit disabled (None) without warning.
    rt_off = RuntimeSection.parse({"nofile_soft_limit": False, "malloc_arena_max": None})
    assert rt_off.nofile_soft_limit is None
    assert rt_off.malloc_arena_max is None
    assert rt_off.problems == ()

    sess = SessionSection.parse({"terminal_continue": "no"})
    assert sess.terminal_continue is False
    assert sess.problems == ()

    att = AttachmentsSection.parse({"storage": "WORKSPACE"})
    assert att.storage == "workspace"
    assert att.problems == ()


def test_invalid_values_fall_back_and_record_problems():
    """Bad types, bool-for-number, NaN/inf, out-of-range, and unknown choices never crash."""
    # Bool must NOT coerce to 1 on FLOAT/INT fields.
    fb = FallbackSection.parse({"min_switch_reset_seconds": True})
    assert fb.min_switch_reset_seconds == 0
    assert len(fb.problems) == 1
    assert fb.problems[0].path == "fallback.min_switch_reset_seconds"

    # Negative violates min_value=0.
    fb_neg = FallbackSection.parse({"min_switch_reset_seconds": -5})
    assert fb_neg.min_switch_reset_seconds == 0
    assert len(fb_neg.problems) == 1

    # Invalid enum choice + float NaN.
    db_bad = DatabaseSection.parse({"journal_mode": "memory", "wal_autocheckpoint": float("nan")})
    assert db_bad.journal_mode == "wal"
    assert db_bad.wal_autocheckpoint is None
    assert {p.path for p in db_bad.problems} == {
        "database.journal_mode",
        "database.wal_autocheckpoint",
    }

    # Runtime is strict_type + fail-open disabled (invalid_value=None) to match _runtime_int.
    for bad_val in (True, -1, 4096.0, "4096"):
        rt_bad = RuntimeSection.parse({"nofile_soft_limit": bad_val})
        assert rt_bad.nofile_soft_limit is None
        assert len(rt_bad.problems) == 1
        assert "disabling" in rt_bad.problems[0].message

    # Non-mapping section value falls back cleanly and records a section-level problem.
    rt_non_map = RuntimeSection.parse("not-a-mapping")
    assert rt_non_map.nofile_soft_limit == 4096
    assert rt_non_map.malloc_arena_max == 4
    assert len(rt_non_map.problems) == 1
    assert rt_non_map.problems[0].path == "runtime"


def test_huge_int_string_and_huge_int_do_not_crash_sibling_fields(monkeypatch):
    """A 5000-digit int string in wal_autocheckpoint never breaks journal_mode (Greptile P1)."""
    giant = "9" * 5000
    db = DatabaseSection.parse({"journal_mode": "delete", "wal_autocheckpoint": giant})
    assert db.journal_mode == "delete"
    assert db.wal_autocheckpoint is None
    assert len(db.problems) == 1
    assert db.problems[0].path == "database.wal_autocheckpoint"

    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly",
        lambda: {"database": {"journal_mode": "delete", "wal_autocheckpoint": giant}},
    )
    assert sqlite_support.resolve_journal_mode() == "delete"

    # Huge int (> 10**308) on STR/FLOAT must not raise OverflowError in math.isfinite.
    huge_int = 10**400
    db_huge = DatabaseSection.parse({"journal_mode": huge_int})
    assert db_huge.journal_mode == "wal"
    assert len(db_huge.problems) == 1
    fb_huge = FallbackSection.parse({"min_switch_reset_seconds": huge_int})
    assert fb_huge.min_switch_reset_seconds == 0
    assert len(fb_huge.problems) == 1


def test_view_and_diagnostics_are_deeply_immutable_and_preserve_unknown_keys():
    """Views, unknown containers, and SchemaProblem.found are immutable; unknown keys keep types."""
    mutable_bad = ["not", "a", "string"]
    db = DatabaseSection.parse(
        {
            "journal_mode": mutable_bad,
            "custom_flag": {"nested": [1, 2, 3]},
            1: "int-key",
            "1": "str-key",
        }
    )
    assert isinstance(db.unknown, Mapping)
    assert db.unknown["custom_flag"]["nested"] == (1, 2, 3)
    # Distinct YAML keys 1 and "1" never collide.
    assert db.unknown[1] == "int-key"
    assert db.unknown["1"] == "str-key"

    # SchemaProblem.found is frozen (cannot mutate caller's list back through diagnostics).
    assert db.problems[0].found == ("not", "a", "string")
    mutable_bad.append("mutated")
    assert db.problems[0].found == ("not", "a", "string")

    # Section-level problem also freezes found.
    bad_section = [{"a": 1}]
    sec_err = DatabaseSection.parse(bad_section)
    assert isinstance(sec_err.problems[0].found, tuple)
    with pytest.raises(TypeError):
        sec_err.problems[0].found[0]["a"] = 2

    with pytest.raises(AttributeError):
        db.journal_mode = "delete"  # type: ignore[misc]  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError):
        db.unknown["injected"] = True  # type: ignore[index]  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError):
        db.unknown["custom_flag"]["x"] = 99


def test_validate_config_structure_and_runtime_readers_share_one_parser(monkeypatch):
    """validate_config_structure() and all Wave-1 runtime readers agree on the same inputs."""
    assert validate_registered_sections(DEFAULT_CONFIG) == []

    # Quoted "false" disables terminal_breadcrumbs.is_enabled() AND passes validation cleanly.
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"session": {"terminal_continue": "false"}})
    assert terminal_breadcrumbs.is_enabled() is False
    assert validate_registered_sections({"session": {"terminal_continue": "false"}}) == []

    # resource_limits agrees with RuntimeSection on valid, disabled, and invalid values.
    assert resource_limits.configured_nofile_soft_limit({"runtime": {"nofile_soft_limit": 2048}}) == 2048
    assert resource_limits.configured_nofile_soft_limit({"runtime": {"nofile_soft_limit": False}}) is None
    assert resource_limits.configured_nofile_soft_limit({"runtime": {"nofile_soft_limit": "4096"}}) is None

    issues = validate_config_structure(
        {
            "database": {"journal_mode": "bogus"},
            "attachments": {"storage": "s3"},
            "fallback": {"min_switch_reset_seconds": -10},
        }
    )
    messages = [i.message for i in issues]
    assert any("database.journal_mode" in m for m in messages)
    assert any("attachments.storage" in m for m in messages)
    assert any("fallback.min_switch_reset_seconds" in m for m in messages)
