"""Exa's own tools: filtered search and Agent runs."""

import json
from types import SimpleNamespace

import pytest

from plugins.web.exa import tools as exa_tools


class _Run(SimpleNamespace):
    def model_dump(self, *, include, **_):
        return {k: v for k, v in vars(self).items() if k in include and v is not None}


class _Exa:
    """The SDK surface the tools use; ``statuses`` are what successive polls report."""

    def __init__(self, statuses=("completed",)):
        self.search_kwargs, self.cancelled, self._statuses = {}, [], list(statuses)
        self.agent = SimpleNamespace(runs=self)

    def search(self, query, **kwargs):
        self.search_kwargs = kwargs
        return SimpleNamespace(results=[SimpleNamespace(
            url="https://a.test", title="A", highlights=["x", "y"], summary="S", published_date="2026-12-01")])

    def _next(self):
        status = self._statuses.pop(0) if len(self._statuses) > 1 else self._statuses[0]
        return _Run(id="run-1", status=status, output={"text": "answer"} if status == "completed" else None,
                    error={"message": "no"} if status == "failed" else None, cost_dollars=None)

    def create(self, **_):
        return self._next()

    def get(self, _run_id):
        return self._next()

    def cancel(self, run_id):
        self.cancelled.append(run_id)


@pytest.fixture
def exa(monkeypatch):
    def install(**kwargs):
        client = _Exa(**kwargs)
        monkeypatch.setattr(exa_tools, "_get_exa_client", lambda: client)
        monkeypatch.setattr(exa_tools.time, "sleep", lambda _s: None)
        return client
    return install


def test_tools_show_only_with_an_exa_key(monkeypatch):
    from hermes_cli.plugins import _ensure_plugins_discovered
    from tools.registry import registry
    _ensure_plugins_discovered()
    for name in ("web_search_advanced", "exa_agent_run"):
        check = registry.get_entry(name).check_fn
        monkeypatch.delenv("EXA_API_KEY", raising=False)
        assert check() is False
        monkeypatch.setenv("EXA_API_KEY", "k")
        assert check() is True


def test_their_results_are_marked_as_untrusted_web_content():
    from agent.tool_dispatch_helpers import _is_untrusted_tool
    assert _is_untrusted_tool("web_search_advanced") and _is_untrusted_tool("exa_agent_run")


def test_search_sends_the_filters_and_returns_rows(exa):
    client = exa()
    out = json.loads(exa_tools.handle_advanced_search({
        "query": "q", "category": "news", "start_published_date": "2026-01-01", "exclude_domains": ["spam.test"],
        "enable_summary": True}))
    assert client.search_kwargs["start_published_date"] == "2026-01-01"
    assert client.search_kwargs["exclude_domains"] == ["spam.test"]
    assert out["data"]["web"] == [{"url": "https://a.test", "title": "A", "description": "x y", "position": 1,
                                   "published_date": "2026-12-01", "summary": "S"}]


@pytest.mark.parametrize("category", ["company", "people"])
def test_filters_exa_refuses_for_a_category_are_dropped_and_named(exa, category):
    client = exa()
    out = json.loads(exa_tools.handle_advanced_search({
        "query": "q", "category": category, "start_published_date": "2026-01-01", "include_domains": ["a.test"]}))
    assert "start_published_date" not in client.search_kwargs
    assert client.search_kwargs["include_domains"] == ["a.test"]
    assert out["success"] is True and out["ignored_filters"] == ["start_published_date"]


def test_agent_run_waits_for_the_answer(exa):
    exa(statuses=("queued", "running", "completed"))
    out = json.loads(exa_tools.handle_agent_run({"instructions": "find"}))
    assert out == {"success": True, "run_id": "run-1", "status": "completed", "output": {"text": "answer"}}


def test_agent_run_reports_a_failure(exa):
    exa(statuses=("failed",))
    out = json.loads(exa_tools.handle_agent_run({"instructions": "find"}))
    assert out["success"] is False and out["error"] == {"message": "no"}


def test_an_interrupted_agent_run_is_cancelled(exa, monkeypatch):
    client = exa(statuses=("running",))
    monkeypatch.setattr(exa_tools, "is_interrupted", lambda: True)
    out = json.loads(exa_tools.handle_agent_run({"instructions": "find"}))
    assert out["error"] == "Interrupted" and client.cancelled == ["run-1"]


def test_a_missing_key_is_an_error_not_a_crash(monkeypatch):
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    out = json.loads(exa_tools.handle_advanced_search({"query": "q"}))
    assert out["success"] is False and "EXA_API_KEY" in out["error"]
