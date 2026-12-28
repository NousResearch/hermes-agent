"""memory.external_prefetch_timeout_seconds reaches MemoryManager at agent init."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent import agent_init, memory_manager
from agent.status_output import StatusOutputMixin
from hermes_cli.config_defaults import DEFAULT_CONFIG


def _quiet_runtime(monkeypatch) -> None:
    monkeypatch.setattr(
        agent_init, "_ra", lambda: SimpleNamespace(logger=logging.getLogger("test"))
    )


class StartupAgent(StatusOutputMixin):
    enabled_toolsets = disabled_toolsets = tools = []
    valid_tool_names = set()
    log_prefix = ""
    quiet_mode = False
    status_callback = notice_callback = tool_progress_callback = None

    def __init__(self, platform):
        self.platform = platform
        self.printed = []

    def _vprint(self, message, **kwargs):
        self.printed.append(message)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (20, 20.0),
        (20.0, 20.0),
        ("20", 20.0),
        (None, None),
        (True, None),  # YAML true must not become a 1s timeout
        (0, None),
        (-1, None),
        ("fast", None),
        ("nan", None),
    ],
)
def test_external_prefetch_timeout_normalization(value, expected):
    assert agent_init._normalize_external_prefetch_timeout(value) == expected


def test_init_memory_passes_configured_prefetch_timeout(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _quiet_runtime(monkeypatch)
    seen: list[float | None] = []

    class SpyMemoryManager:
        def __init__(self, *, external_prefetch_timeout=None):
            seen.append(external_prefetch_timeout)
            self.providers = []

        def add_provider(self, provider):
            self.providers.append(provider)

        def initialize_for_agent(self, **kwargs):
            return False

    monkeypatch.setattr(memory_manager, "MemoryManager", SpyMemoryManager)
    monkeypatch.setattr(agent_init, "resolve_memory_provider", lambda *a, **k: None)
    agent = StartupAgent("cli")
    agent_init._init_memory(
        agent,
        {"memory": {"provider": "slow-backend", "external_prefetch_timeout_seconds": 20.0}},
        False,
        "cli",
    )
    assert seen == [20.0]


def test_init_memory_leaves_default_when_timeout_unset(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _quiet_runtime(monkeypatch)
    seen: list[float | None] = []

    class SpyMemoryManager:
        def __init__(self, *, external_prefetch_timeout=None):
            seen.append(external_prefetch_timeout)
            self.providers = []

        def add_provider(self, provider):
            pass

        def initialize_for_agent(self, **kwargs):
            return False

    monkeypatch.setattr(memory_manager, "MemoryManager", SpyMemoryManager)
    monkeypatch.setattr(agent_init, "resolve_memory_provider", lambda *a, **k: None)
    agent = StartupAgent("cli")
    agent_init._init_memory(agent, {"memory": {"provider": "slow-backend"}}, False, "cli")
    assert seen == [None]


def test_default_config_advertises_the_timeout():
    assert DEFAULT_CONFIG["memory"]["external_prefetch_timeout_seconds"] == 8.0
