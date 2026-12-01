"""``compression.adaptive`` parsing: defaults, validation and backward compatibility."""

from __future__ import annotations

import dataclasses

import pytest

from agent.adaptive_compression import AdaptiveCompressionConfig, parse_adaptive_config
from hermes_cli.config import DEFAULT_CONFIG


def test_missing_section_is_disabled_without_warnings():
    config, warnings = parse_adaptive_config(None)
    assert config == AdaptiveCompressionConfig()
    assert config.enabled is False
    assert warnings == []


def test_shipped_default_config_parses_to_dataclass_defaults():
    """DEFAULT_CONFIG and the dataclass are the same defaults, so `hermes config set` keys are all real."""
    config, warnings = parse_adaptive_config(DEFAULT_CONFIG["compression"]["adaptive"])
    assert warnings == []
    assert config == AdaptiveCompressionConfig()
    assert set(DEFAULT_CONFIG["compression"]["adaptive"]) == {f.name for f in dataclasses.fields(config)}


def test_enabled_section_overrides_only_given_keys():
    config, warnings = parse_adaptive_config(
        {"enabled": True, "min_context_tokens": 32768, "threshold_mode": "Relative", "cooldown_seconds": 0}
    )
    assert warnings == []
    assert config.enabled is True
    assert config.min_context_tokens == 32768
    assert config.threshold_mode == "relative"
    assert config.cooldown_seconds == 0.0
    assert config.min_tokens_per_second == AdaptiveCompressionConfig.min_tokens_per_second


def test_string_booleans_are_accepted():
    config, warnings = parse_adaptive_config({"enabled": "true", "local_only": "off"})
    assert (config.enabled, config.local_only, warnings) == (True, False, [])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("min_tokens_per_second", 0),
        ("min_tokens_per_second", -3.0),
        ("relative_speed_threshold", 1.5),
        ("relative_speed_threshold", 0),
        ("threshold_mode", "fastest"),
        ("consecutive_slow_samples", 0),
        ("consecutive_slow_samples", 2.5),
        ("min_context_tokens", -1),
        ("min_context_tokens", True),
        ("cooldown_seconds", "soon"),
        ("min_speed_improvement_ratio", 0.9),
        ("max_ineffective_attempts", 0),
        ("enabled", "maybe"),
        ("min_tokens_per_second", float("nan")),
    ],
)
def test_invalid_value_warns_and_keeps_default(key, value):
    config, warnings = parse_adaptive_config({key: value})
    assert config == AdaptiveCompressionConfig()
    assert len(warnings) == 1 and f"compression.adaptive.{key}" in warnings[0]


def test_unknown_key_is_reported_and_ignored():
    config, warnings = parse_adaptive_config({"enabled": True, "dynamic_target": {"enabled": True}})
    assert config.enabled is True
    assert warnings == ["compression.adaptive.dynamic_target is not a known key and is ignored."]


def test_non_mapping_section_disables_feature():
    config, warnings = parse_adaptive_config(True)
    assert config.enabled is False
    assert "must be a mapping" in warnings[0]
