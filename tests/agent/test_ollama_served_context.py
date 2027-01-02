"""Ollama's /v1 route drops the requested num_ctx; /api/ps shows the window it loaded (#43900, #132607)."""

import threading
from types import SimpleNamespace

import httpx
import pytest

from agent import ollama_served_context
from agent.ollama_served_context import check_served_context


@pytest.fixture
def ollama(monkeypatch):
    """Per-model (loaded, detected) windows; ``gate`` holds /api/ps back."""
    server = SimpleNamespace(windows={"big": (4096, 131072)}, gate=threading.Event(), probes=[])

    def loaded(model, base_url, api_key):
        assert server.gate.wait(10)
        server.probes.append(model)
        return server.windows[model][0]

    monkeypatch.setattr(ollama_served_context, "query_ollama_served_context", loaded)
    monkeypatch.setattr("agent.model_metadata.query_ollama_num_ctx", lambda model, *a, **k: server.windows[model][1])
    return server


def _agent():
    agent = SimpleNamespace(model="big", base_url="http://localhost:11434/v1", api_key="ollama", _ollama_num_ctx=131072, warnings=[])
    agent._emit_startup_warning = agent.warnings.append
    return agent


def _join():
    for thread in threading.enumerate():
        if thread.name == "ollama-served-context":
            thread.join(10)


def test_a_smaller_loaded_window_warns_once_without_holding_the_reply(ollama):
    agent = _agent()
    check_served_context(agent)  # first chunk: returns while /api/ps still hangs
    check_served_context(agent, replied=True)
    assert agent.warnings == []
    ollama.gate.set()
    _join()
    check_served_context(agent, replied=True)
    _join()
    assert len(agent.warnings) == 1 and "4,096" in agent.warnings[0] and "131,072" in agent.warnings[0]


def test_each_model_is_checked_against_its_own_window(ollama):
    ollama.gate.set()
    ollama.windows = {"big": (131072, 131072), "small": (8192, 8192), "cut": (4096, 65536)}
    agent = _agent()
    for agent.model in ("big", "small", "cut", "big"):
        check_served_context(agent)
        _join()
        check_served_context(agent, replied=True)
    assert ollama.probes == ["big", "small", "cut"]
    assert len(agent.warnings) == 1 and "65,536" in agent.warnings[0]


def test_a_finding_made_while_the_reply_streams_waits_for_its_end(ollama):
    ollama.gate.set()
    agent = _agent()
    check_served_context(agent)
    _join()
    assert agent.warnings == []  # never inside the answer
    check_served_context(agent, replied=True)
    assert len(agent.warnings) == 1  # on the turn's own thread, so the turn cannot end first


def test_the_probe_sends_the_configured_headers(monkeypatch):
    seen = {}

    def client(**kwargs):
        seen.update(kwargs["headers"])
        raise httpx.ConnectError("stop here")

    monkeypatch.setattr("agent.model_metadata.probe_headers", lambda key, base_url="": {"x-proxy": base_url})
    monkeypatch.setattr(httpx, "Client", client)
    ollama_served_context.query_ollama_served_context("big", "http://localhost:11434/v1")
    assert seen == {"x-proxy": "http://localhost:11434/v1"}
