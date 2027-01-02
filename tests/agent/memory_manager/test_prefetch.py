"""ProviderPrefetch: a provider's prefetch raising on its worker thread (the plugin boundary)."""

import threading
from unittest.mock import patch

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_manager.manager import _StuckCallGate
from agent.memory_manager.prefetch import ProviderPrefetch
from agent.memory_provider import MemoryProvider, RecallOutcome


class _PluginSpecificError(Exception):
    """A type no core code knows: what an arbitrary external backend raises."""


class _ThrowingProvider(MemoryProvider):
    def __init__(self):
        self.error: Exception | None = _PluginSpecificError("backend down")
        self.threads: list[str] = []

    @property
    def name(self) -> str:
        return "flaky"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        pass

    def get_tool_schemas(self) -> list[dict]:
        return []

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self.threads.append(threading.current_thread().name)
        if self.error is not None:
            raise self.error
        return "- router-7 replaced on 3 Feb"


class _RecordingGate(_StuckCallGate):
    def __init__(self):
        super().__init__()
        self.left: list[bool] = []

    def leave(self, key, token, *, ok):
        self.left.append(ok)
        super().leave(key, token, ok=ok)


def test_a_provider_error_reaches_the_caller_unchanged_and_releases_the_gate_as_failed():
    gate, provider = _RecordingGate(), _ThrowingProvider()
    prefetch = ProviderPrefetch(gate, timeout=5.0)
    key = ("home", provider.name)
    raised = provider.error
    with pytest.raises(_PluginSpecificError) as caught:
        prefetch.run(provider, "q", session_id="s", key=key)
    assert caught.value is raised  # the plugin's own exception object, not a wrapper
    assert provider.threads == ["memory-prefetch-flaky"]  # it was raised on the worker thread
    assert gate.left == [False] and key not in gate.calls
    assert prefetch.outcomes == {"flaky": RecallOutcome.FAILED}

    provider.error = None  # the backend recovers: the next call is admitted and recalls
    assert prefetch.run(provider, "q", session_id="s", key=key) == "- router-7 replaced on 3 Feb"
    assert gate.left == [False, True] and key not in gate.calls
    assert prefetch.outcomes == {"flaky": RecallOutcome.RECALLED}


def test_the_manager_turns_a_provider_error_into_a_failed_turn_and_recovers_on_the_next():
    provider = _ThrowingProvider()
    with patch("hermes_cli.config.load_config", return_value={"memory": {}}):
        mgr = MemoryManager(external_prefetch_timeout=5.0)
        mgr.add_provider(provider)
    assert mgr.prefetch_all("what about router-7", session_id="s") == ""
    assert mgr.recall_outcomes() == {"flaky": RecallOutcome.FAILED}
    provider.error = None
    assert mgr.prefetch_all("what about router-7", session_id="s") == "- router-7 replaced on 3 Feb"
    assert mgr.recall_outcomes() == {"flaky": RecallOutcome.RECALLED}
