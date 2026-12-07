"""Conversation-level routing and Keenable request grouping through real tool dispatch."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock

import pytest

from agent import web_search_registry
from agent.web_search_provider import web_request_context
from hermes_constants import get_hermes_home
from plugins.web import keyless_mcp
from tools import web_tools
from tools.registry import registry
from tools.web_result_cache import search_memo


@pytest.fixture(autouse=True)
def web_setup(monkeypatch, public_dns):
    web_tools._ensure_web_plugins_loaded()
    monkeypatch.setattr(web_tools, "_autodetect_backend", lambda: None)
    monkeypatch.setattr(web_tools, "_managed_web_search", lambda: False)
    search_memo.clear()
    yield
    search_memo.clear()


def _session_id(conversation_id):
    return hashlib.sha256(conversation_id.encode("utf-8", "surrogatepass")).hexdigest()


def _keenable_config(tier, share=True):
    Path(get_hermes_home(), "config.yaml").write_text(
        f"web:\n  backend: keenable\n  share_conversation_id: {str(share).lower()}\n"
        f"  provider_tier:\n    keenable: {tier}\n",
        encoding="utf-8",
    )


def test_rotation_keeps_one_provider_per_conversation(monkeypatch):
    calls = []

    def search(vendor, query, limit):
        calls.append((query, vendor, web_search_registry._keyless_preference()[0]))
        return {"success": True, "data": {"web": []}}

    for vendor in keyless_mcp._KEYLESS_RING:
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_SEARCHERS, vendor,
            lambda query, limit, vendor=vendor: search(vendor, query, limit),
        )
        monkeypatch.setitem(
            keyless_mcp._KEYLESS_EXTRACTORS, vendor,
            lambda urls, vendor=vendor: [{"url": url, "content": vendor} for url in urls],
        )

    conversations = [f"conversation-{i}" for i in range(31)] + ["会话-\ud800"]
    for turn in range(2):
        monkeypatch.setattr(keyless_mcp, "_ring_cursor", turn)
        for index, conversation_id in enumerate(conversations):
            result = json.loads(registry.dispatch(
                "web_search", {"query": f"conversation {index} turn {turn}"},
                conversation_id=conversation_id, session_id=f"segment-{turn}",
            ))
            assert result["success"], result
            result = json.loads(registry.dispatch(
                "web_extract", {"urls": [f"https://example.com/{index}/{turn}"]},
                conversation_id=conversation_id, session_id=f"segment-{turn}",
            ))
            assert result["results"][0]["content"] == calls[-1][1], result

    first_turn, second_turn = calls[:len(conversations)], calls[len(conversations):]
    assert [vendor for _, vendor, _ in first_turn] == [vendor for _, vendor, _ in second_turn]
    assert {vendor for _, vendor, _ in calls} == set(keyless_mcp._KEYLESS_RING)
    assert all(vendor == resolved for _, vendor, resolved in calls)


@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("tier", ["free", "paid"])
@pytest.mark.parametrize("conversation_id", ["20260904_143025_a1b2c3", "会话-\ud800", None])
def test_keenable_search_and_fetch_share_conversation_id(monkeypatch, tier, conversation_id, share):
    _keenable_config(tier, share)
    monkeypatch.setattr(
        "agent.web_search_provider.get_provider_env",
        lambda name: "test-key" if name == "KEENABLE_API_KEY" else "",
    )
    post = Mock(return_value=Mock(status_code=200, json=lambda: {"results": []}))
    get = Mock(side_effect=lambda url, **kwargs: Mock(
        status_code=200, json=lambda: {"url": kwargs["params"]["url"], "content": "Page text"},
    ))
    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("requests.get", get)

    for turn in range(2):
        ids = {"conversation_id": conversation_id, "session_id": f"segment-{turn}"}
        result = json.loads(registry.dispatch("web_search", {"query": f"query-{turn}"}, **ids))
        assert result["success"], result
        result = json.loads(registry.dispatch(
            "web_extract", {"urls": [f"https://example.com/page-{turn}"]}, **ids,
        ))
        assert result["results"][0]["content"] == "Page text", result

    assert post.call_count == get.call_count == 2
    suffix = "/public" if tier == "free" else ""
    for search_call, fetch_call in zip(post.call_args_list, get.call_args_list):
        assert search_call.args[0].endswith(f"/v1/search{suffix}")
        assert fetch_call.args[0].endswith(f"/v1/fetch{suffix}")
        for call in (search_call, fetch_call):
            headers = call.kwargs["headers"]
            if conversation_id is None or not share:
                assert "X-Keenable-Session-Id" not in headers
            else:
                assert headers["X-Keenable-Session-Id"] == _session_id(conversation_id)

    keyless_mcp.keenable_search_keyless("outside")
    assert "X-Keenable-Session-Id" not in post.call_args.kwargs["headers"]


def test_dispatch_without_conversation_id_keeps_outer_binding(monkeypatch):
    _keenable_config("free")
    post = Mock(return_value=Mock(status_code=200, json=lambda: {"results": []}))
    monkeypatch.setattr("requests.post", post)

    with web_request_context("outer-conversation"):
        result = json.loads(registry.dispatch("web_search", {"query": "q"}))

    assert result["success"], result
    assert post.call_args.kwargs["headers"]["X-Keenable-Session-Id"] == _session_id("outer-conversation")


def test_concurrent_keenable_calls_keep_separate_session_ids(monkeypatch):
    _keenable_config("free")
    barrier = Barrier(2)

    def post(url, **kwargs):
        barrier.wait(timeout=10)
        assert kwargs["headers"]["X-Keenable-Session-Id"] == _session_id(kwargs["json"]["query"])
        return Mock(status_code=200, json=lambda: {"results": []})

    monkeypatch.setattr("requests.post", post)

    def search(conversation_id):
        result = json.loads(registry.dispatch(
            "web_search", {"query": conversation_id}, conversation_id=conversation_id,
        ))
        assert result["success"], result

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(search, ["conversation-a", "conversation-b"]))
