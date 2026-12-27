"""``compression.in_place`` is deprecated: compaction always runs in place.

A config that still says ``in_place: false`` (the retired rotating mode) must load without error, resolve to
in-place compaction and log one deprecation warning per process; any other value, or no key, stays silent.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent.agent_init import _parse_compression_config
from agent.compaction import in_place_config
from agent.compaction.in_place_config import IN_PLACE_DEPRECATION_WARNING, in_place_compaction
from hermes_cli.config import DEFAULT_CONFIG

_FALSY = st.sampled_from([False, 0, "false", "False", "no", "off", "0", "", " false "])
_TRUTHY = st.sampled_from([True, 1, "true", "yes", "on", "1", None])
_OTHER_KEYS = st.dictionaries(
    st.sampled_from(["threshold", "target_ratio", "protect_last_n", "enabled"]),
    st.sampled_from([0.5, 0.2, 20, True]),
    max_size=3,
)


def _agent():
    return SimpleNamespace(model="m", provider="openrouter", api_mode="chat_completions", quiet_mode=True)


def _deprecation_records(caplog):
    return [r for r in caplog.records if r.getMessage() == IN_PLACE_DEPRECATION_WARNING]


@pytest.fixture
def fresh_process(monkeypatch):
    """Each case starts as a process that has not warned yet."""
    monkeypatch.setattr(in_place_config, "_deprecation_warned", False)


def test_in_place_is_no_longer_a_shipped_default():
    assert "in_place" not in DEFAULT_CONFIG["compression"]


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(value=_FALSY, other=_OTHER_KEYS, loads=st.integers(min_value=1, max_value=4))
def test_legacy_false_migrates_to_in_place_with_one_warning(caplog, monkeypatch, value, other, loads):
    monkeypatch.setattr(in_place_config, "_deprecation_warned", False)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        results = [
            _parse_compression_config(_agent(), {"compression": {**other, "in_place": value}}).in_place
            for _ in range(loads)
        ]
    assert results == [True] * loads
    records = _deprecation_records(caplog)
    assert len(records) == 1
    assert records[0].levelno == logging.WARNING


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(value=_TRUTHY, present=st.booleans(), other=_OTHER_KEYS)
def test_true_or_absent_in_place_stays_silent(caplog, monkeypatch, value, present, other):
    monkeypatch.setattr(in_place_config, "_deprecation_warned", False)
    cfg = {**other, **({"in_place": value} if present else {})}
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert in_place_compaction(cfg) is True
    assert _deprecation_records(caplog) == []


def test_config_without_a_compression_section_compacts_in_place(fresh_process, caplog):
    with caplog.at_level(logging.WARNING):
        assert _parse_compression_config(_agent(), {}).in_place is True
    assert _deprecation_records(caplog) == []


def test_warning_names_the_key_and_the_new_behavior():
    assert "compression.in_place: false is deprecated and ignored" in IN_PLACE_DEPRECATION_WARNING
    assert "compaction now always runs in-place" in IN_PLACE_DEPRECATION_WARNING
