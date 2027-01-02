"""Regression tests for #181279: mixed-depth version sorting in _model_sort_key / resolve_alias."""

import itertools

import pytest

from hermes_cli import model_switch as ms, models
from hermes_cli.model_switch import _model_sort_key


@pytest.mark.parametrize(
    ("version", "expected_order"),
    [
        ("2.5.0", ["mimo-v2.5-pro", "mimo-v2.5.0"]),
        ("2.5.1", ["mimo-v2.5.1", "mimo-v2.5-pro"]),
        ("2.5", ["mimo-v2.5-pro", "mimo-v2.5"]),
    ],
)
def test_resolve_alias_mixed_depth_version_and_ranked_suffix(monkeypatch, version, expected_order):
    """Mixed-depth version ending in zero alongside a ranked suffix must raise AmbiguousAliasError,
    never TypeError."""
    ids = [f"mimo-v{version}", "mimo-v2.5-pro"]
    monkeypatch.setattr(ms, "_external_process_catalog", lambda provider: ([], {}))
    monkeypatch.setattr(ms, "match_direct_alias", lambda *a: None)
    monkeypatch.setattr(ms, "list_provider_models", lambda p: ids.copy())
    monkeypatch.setattr(ms, "is_aggregator", lambda p: False)
    monkeypatch.setattr(models, "static_catalog", lambda p: [])

    with pytest.raises(ms.AmbiguousAliasError) as exc_info:
        ms.resolve_alias("mimo", "synthetic")
    assert exc_info.value.candidates == expected_order


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("mimo", ["mimo-v2.5.1", "mimo-v2.5-pro", "mimo-v2.5"]),
        ("mimo", ["mimo-v2.5.1", "mimo-v2.5-pro", "mimo-v2.5.0"]),
        ("mimo", ["mimo-v2.5.0.1", "mimo-v2.5-pro", "mimo-v2.5.0"]),
        ("mimo", ["mimo-v2.5", "mimo-v2", "mimo-v0", "mimo-omni"]),
        ("mimo", ["mimo-v0.1", "mimo-v0-pro", "mimo-v0.0.0", "mimo-omni"]),
        (
            "xiaomi/mimo",
            ["xiaomi/mimo-v2.5.1", "xiaomi/mimo-v2.5-pro", "xiaomi/mimo-v2.5.0"],
        ),
        (
            "claude-opus",
            [
                "claude-opus-4-8",
                "claude-opus-4-8-20260201",
                "claude-opus-4-8-20250514",
                "claude-opus-4-1",
                "claude-opus-4-20250514",
            ],
        ),
        (
            "gpt",
            ["gpt-6-astra", "gpt-6-sol", "gpt-6-luna", "gpt-5.6-sol"],
        ),
    ],
)
def test_model_sort_key_permutation_invariant_across_mixed_depths(prefix, expected):
    """Every permutation of a catalog group sorts cleanly without TypeError to the expected order."""
    for perm in itertools.permutations(expected):
        assert sorted(perm, key=lambda m: _model_sort_key(m, prefix)) == expected
