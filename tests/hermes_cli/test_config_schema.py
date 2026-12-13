"""Tests for incremental typed config section schemas (#151791 Step 7)."""

from __future__ import annotations

from collections.abc import Mapping

import pytest

from hermes_cli.config import validate_config_structure
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.config_schema import (
    AttachmentsSection,
    DatabaseSection,
    FallbackSection,
    FieldKind,
    FieldSpec,
    RuntimeSection,
    SectionSchema,
    SessionSection,
    field_spec,
    registered_sections,
    section_for_path,
    validate_registered_sections,
)
from hermes_cli.config_store import ConfigLayer, ConfigStore


def test_registered_sections_match_default_config_exactly():
    """Every registered SectionSchema is the single source of truth for its DEFAULT_CONFIG block."""
    expected = {
        ("fallback",): {"min_switch_reset_seconds": 0},
        ("database",): {
            "journal_mode": "wal",
            "wal_autocheckpoint": None,
            "journal_size_limit": None,
        },
        ("runtime",): {"nofile_soft_limit": 4096, "malloc_arena_max": 4},
        ("session",): {"terminal_continue": True},
        ("attachments",): {"storage": "hermes-home"},
    }
    for path, expected_defaults in expected.items():
        schema_cls = section_for_path(path)
        assert schema_cls is not None
        assert schema_cls.defaults() == expected_defaults
        node = DEFAULT_CONFIG
        for part in path:
            node = node[part]
        assert node == expected_defaults

    assert len(registered_sections()) >= len(expected)
    jm_spec = field_spec("database.journal_mode")
    assert jm_spec is not None
    assert jm_spec.choices == frozenset({"wal", "delete"})
    assert field_spec("nonexistent.field") is None


def test_parse_valid_coercions_and_nullable_false_as_none():
    """Valid YAML forms coerce cleanly with zero SchemaProblems."""
    db = DatabaseSection.parse(
        {"journal_mode": " DELETE ", "wal_autocheckpoint": "2000", "journal_size_limit": -1}
    )
    assert db.journal_mode == "delete"
    assert db.wal_autocheckpoint == 2000
    assert db.journal_size_limit == -1
    assert db.problems == ()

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


def test_invalid_values_fall_back_to_default_and_record_problems():
    """Bad types, bool-for-int, NaN/inf, out-of-range, and unknown choices never crash."""
    # Bool must NOT silently coerce to int 1 on INT fields.
    fb = FallbackSection.parse({"min_switch_reset_seconds": True})
    assert fb.min_switch_reset_seconds == 0
    assert len(fb.problems) == 1
    assert fb.problems[0].path == "fallback.min_switch_reset_seconds"

    # Negative violates min_value=0.
    fb_neg = FallbackSection.parse({"min_switch_reset_seconds": -5})
    assert fb_neg.min_switch_reset_seconds == 0
    assert len(fb_neg.problems) == 1

    # Invalid enum choice + non-int + float NaN.
    db_bad = DatabaseSection.parse(
        {
            "journal_mode": "memory",
            "wal_autocheckpoint": float("nan"),
            "journal_size_limit": -2,
        }
    )
    assert db_bad.journal_mode == "wal"
    assert db_bad.wal_autocheckpoint is None
    assert db_bad.journal_size_limit is None
    assert {p.path for p in db_bad.problems} == {
        "database.journal_mode",
        "database.wal_autocheckpoint",
        "database.journal_size_limit",
    }

    # Non-mapping section value falls back to all defaults and records a section-level problem.
    rt_bad = RuntimeSection.parse("not-a-mapping")
    assert rt_bad.nofile_soft_limit == 4096
    assert rt_bad.malloc_arena_max == 4
    assert len(rt_bad.problems) == 1
    assert rt_bad.problems[0].path == "runtime"


def test_view_is_deeply_immutable_and_preserves_unknown_keys():
    """Views forbid attribute writes AND wrap unknown/nested containers in immutable proxies."""
    db = DatabaseSection.parse(
        {
            "journal_mode": "wal",
            "custom_flag": {"nested": [1, 2, 3]},
        }
    )
    assert isinstance(db.unknown, Mapping)
    assert db.unknown["custom_flag"]["nested"] == (1, 2, 3)

    with pytest.raises(AttributeError):
        db.journal_mode = "delete"  # type: ignore[misc]  # ty: ignore[invalid-assignment]

    # Unlike a plain dict, unknown cannot be mutated on a shared/cached view.
    with pytest.raises(TypeError):
        db.unknown["injected"] = True  # type: ignore[index]  # ty: ignore[invalid-assignment]

    with pytest.raises(TypeError):
        db.unknown["custom_flag"]["x"] = 99

    # to_dict() round-trips declared fields + unknown back to mutable YAML-safe containers.
    dumped = db.to_dict()
    assert dumped == {
        "journal_mode": "wal",
        "wal_autocheckpoint": None,
        "journal_size_limit": None,
        "custom_flag": {"nested": [1, 2, 3]},
    }
    dumped["custom_flag"]["nested"].append(4)
    assert db.unknown["custom_flag"]["nested"] == (1, 2, 3)


def test_text_field_preserves_numeric_looking_strings():
    """TEXT fields preserve opaque numeric-looking strings (e.g. '0012345') verbatim."""

    class _LocalSample(SectionSchema):
        # Empty SECTION_PATH stays unregistered (local test fixture).
        SECTION_PATH = ()
        FIELDS = (
            FieldSpec("account_id", "", FieldKind.TEXT),
            FieldSpec("ratio", 0.5, FieldKind.FLOAT, min_value=0.0, max_value=1.0),
        )
        account_id: str
        ratio: float

    sample = _LocalSample.parse({"account_id": "0012345", "ratio": "0.75"})
    assert sample.account_id == "0012345"
    assert sample.ratio == 0.75
    assert sample.problems == ()

    bad_ratio = _LocalSample.parse({"ratio": float("inf")})
    assert bad_ratio.ratio == 0.5
    assert len(bad_ratio.problems) == 1


def test_validate_config_structure_surfaces_registered_schema_problems():
    """validate_config_structure() reports SchemaProblems as ConfigIssues."""
    clean_issues = validate_registered_sections(DEFAULT_CONFIG)
    assert clean_issues == []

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


def test_config_store_section_reads_typed_view(tmp_path, monkeypatch):
    """ConfigStore.section() reads and validates a typed section from the active config."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    ConfigStore.clear_all_caches()

    store = ConfigStore.for_home(home)
    assert store.section(DatabaseSection).journal_mode == "wal"

    store.set_key("database.journal_mode", "delete")
    db = store.section(DatabaseSection, layer=ConfigLayer.EFFECTIVE)
    assert db.journal_mode == "delete"
    assert db.problems == ()
