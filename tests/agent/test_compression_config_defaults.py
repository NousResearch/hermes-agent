"""A failed config load hands ``_parse_compression_config`` ``{}``; every key must fall back to
DEFAULT_CONFIG, and an explicit ``threshold_tokens: null`` must stay the ratio-only opt-out.
Retired keys (``micro_compact*``) left in an existing config.yaml are ignored, never an error."""

import logging
from types import SimpleNamespace

import pytest

from agent.agent_init import _parse_compression_config
from hermes_cli.config import DEFAULT_CONFIG


def _agent():
    return SimpleNamespace(model="m", provider="openrouter", api_mode="chat_completions", quiet_mode=True)


@pytest.mark.parametrize(
    ("agent_cfg", "expected"),
    [
        ({}, DEFAULT_CONFIG["compression"]["threshold_tokens"]),  # config-load failure → shipped default
        ({"compression": {"threshold_tokens": None}}, None),  # explicit null → ratio-only opt-out
    ],
)
def test_threshold_tokens_default_and_null_opt_out(agent_cfg, expected):
    cs = _parse_compression_config(_agent(), agent_cfg)
    assert cs.threshold_tokens == expected
    assert cs.threshold == DEFAULT_CONFIG["compression"]["threshold"]


_RETIRED_MICRO = "compression.micro_compact is deprecated and removed"


@pytest.fixture
def fresh_retired_warning(monkeypatch):
    monkeypatch.setattr("agent.agent_init._micro_compact_retired_warned", False)


def test_legacy_micro_compact_config_warns_once_and_is_ignored(fresh_retired_warning, caplog):
    legacy = {"compression": {
        "micro_compact": True, "micro_compact_every_n_turns": "not-a-number",
        "micro_compact_defrag_threshold_tokens": -5,
    }}
    with caplog.at_level(logging.WARNING):
        first = _parse_compression_config(_agent(), legacy)
        second = _parse_compression_config(_agent(), legacy)

    warnings = [r.getMessage() for r in caplog.records if _RETIRED_MICRO in r.getMessage()]
    assert len(warnings) == 1
    assert "background prepared compaction is enabled by default" in warnings[0]
    for cs in (first, second):
        assert cs.prepare_ahead is True
        assert not any(name.startswith("micro_compact") for name in vars(cs))
    assert not any(key.startswith("micro_compact") for key in DEFAULT_CONFIG["compression"])


@pytest.mark.parametrize("value", [False, None, "false"])
def test_a_disabled_legacy_micro_compact_key_stays_silent(fresh_retired_warning, caplog, value):
    with caplog.at_level(logging.WARNING):
        _parse_compression_config(_agent(), {"compression": {"micro_compact": value}})
    assert not [r for r in caplog.records if _RETIRED_MICRO in r.getMessage()]


def test_an_agent_built_from_a_legacy_config_file_loads_with_prepared_compaction(fresh_retired_warning, caplog):
    """The real path: config.yaml on disk still enables micro-compaction; AIAgent construction neither
    raises nor wires the removed mode, and background prepared compaction is on."""
    import os
    from pathlib import Path
    from unittest.mock import patch

    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        "compression:\n  micro_compact: true\n  micro_compact_every_n_turns: 3\n"
        "  micro_compact_defrag_threshold_tokens: 4000\n", encoding="utf-8")
    with patch("agent.process_bootstrap.OpenAI"), caplog.at_level(logging.WARNING):
        from run_agent import AIAgent
        agent = AIAgent(api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    try:
        assert agent.context_compressor.prepared_compaction is not None
        assert not [name for name in vars(agent.context_compressor) if "micro" in name]
        assert [r for r in caplog.records if _RETIRED_MICRO in r.getMessage()]
    finally:
        agent.close()
