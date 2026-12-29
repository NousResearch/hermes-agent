"""Regression for #4058: memory provider discovery/load failures warn instead of staying silent."""

import logging
from types import SimpleNamespace

from hermes_cli import memory_setup

LOG = "hermes_cli.memory_setup"


def test_discovery_failure_warns_and_returns_empty(monkeypatch, caplog):
    def boom():
        raise RuntimeError("discovery exploded")

    monkeypatch.setattr("plugins.memory.discover_memory_providers", boom)

    with caplog.at_level(logging.WARNING, logger=LOG):
        assert memory_setup._get_available_providers() == []

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("plugins.memory" in msg and "discovery exploded" in msg for msg in warnings)


def test_broken_candidate_warns_and_is_skipped_others_kept(monkeypatch, caplog):
    good = SimpleNamespace(get_config_schema=lambda: [])

    def load(name):
        if name == "broken":
            raise RuntimeError("import failed for broken")
        return good

    monkeypatch.setattr(
        "plugins.memory.discover_memory_providers",
        lambda: [("broken", "desc", True), ("good", "desc", True)],
    )
    monkeypatch.setattr("plugins.memory.load_memory_provider", load)

    with caplog.at_level(logging.WARNING, logger=LOG):
        providers = memory_setup._get_available_providers()

    assert [(name, provider) for name, _, provider in providers] == [("good", good)]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("broken" in msg and "import failed for broken" in msg for msg in warnings)
