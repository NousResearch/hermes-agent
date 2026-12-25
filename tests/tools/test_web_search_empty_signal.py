"""A search that succeeds with zero results must say so in its own result (arXiv:2610.05348).

``{"success": true, "data": {"web": []}}`` reads as a finished lookup; weak models filled it with
invented facts. Real results and provider failures pass through unchanged.
"""

import json
from types import SimpleNamespace

import pytest

import tools.web_tools as web_tools

HIT = {"success": True, "data": {"web": [{"url": "https://x.example", "title": "X", "description": "d", "position": 1}]}}
FAILURE = {"success": False, "error": "quota exceeded"}


@pytest.mark.parametrize("reply, signalled", [
    ({"success": True, "data": {"web": []}}, True),
    (HIT, False),
    (FAILURE, False),
])
def test_only_an_empty_success_is_signalled(monkeypatch, reply, signalled):
    provider = SimpleNamespace(name="stub", supports_search=lambda: True, search=lambda query, limit: reply)
    monkeypatch.setattr("agent.web_search_registry.get_provider", lambda name: provider)
    monkeypatch.setattr(web_tools, "_get_search_backend", lambda: "stub")
    monkeypatch.setattr(web_tools, "_rescue_eligible", lambda provider: False)
    monkeypatch.setattr("tools.web_result_cache.search_memo.lookup", lambda *a: None)
    monkeypatch.setattr("tools.web_result_cache.search_memo.store", lambda *a: None)

    result = json.loads(web_tools.web_search_tool("q"))

    assert result.get("gather_aborted", False) is signalled
    assert {key: result[key] for key in reply} == reply
    if not signalled:
        assert result == reply
