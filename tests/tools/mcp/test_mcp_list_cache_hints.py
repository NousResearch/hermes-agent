"""SEP-2549 cache hints read by ``_paginate_full_list``: only hints the server sent are recorded."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from mcp.types import ListToolsResult

from tools.mcp.connection import _paginate_full_list


def _cache_meta(result) -> dict:
    async def list_method():
        return result

    meta: dict = {}
    asyncio.run(_paginate_full_list(list_method, "tools", "srv", cache_meta_out=meta))
    return meta


@pytest.mark.parametrize(
    "result",
    [ListToolsResult(tools=[]), ListToolsResult.model_validate({"tools": []})],
    ids=["constructed", "validated"],
)
def test_sdk_defaults_are_not_hints(result):
    assert _cache_meta(result) == {}


@pytest.mark.parametrize("ttl_ms", [60_000, 0])
def test_explicit_ttl_is_recorded(ttl_ms):
    assert _cache_meta(ListToolsResult.model_validate({"tools": [], "ttlMs": ttl_ms})) == {"ttl_ms": ttl_ms}


def test_explicit_cache_scope_is_recorded():
    result = ListToolsResult.model_validate({"tools": [], "cacheScope": "public"})
    assert _cache_meta(result) == {"cache_scope": "public"}


def test_non_pydantic_result_reads_attributes():
    assert _cache_meta(SimpleNamespace(tools=[])) == {}
    assert _cache_meta(SimpleNamespace(tools=[], ttlMs=30_000, cacheScope="private")) == {
        "ttl_ms": 30_000,
        "cache_scope": "private",
    }
