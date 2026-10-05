"""MCP servers and tools with non-ASCII names keep one distinct, callable tool per published name."""

import json
import re

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.schema import (
    config_fingerprint,
    get_cached_entry,
    mcp_prefixed_tool_name,
    utility_tools_from_cache_entry,
    write_cache_entry,
)
from tools.registry import registry


@pytest.mark.parametrize(
    "pairs",
    [
        [("weather", "天气实况"), ("weather", "生活指数"), ("weather", "____")],
        [("天气", "search"), ("地图", "search"), ("__", "search")],
        [("weather", "预报" * 50 + tail) for tail in ("甲", "乙")],
        [("服务" * 50 + tail, "search") for tail in ("甲", "乙")],
    ],
)
def test_unicode_names_keep_distinct_stable_provider_valid_identities(pairs):
    names = [mcp_prefixed_tool_name(*pair) for pair in pairs]
    assert len(set(names)) == len(pairs)
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) for name in names)
    assert names == [mcp_prefixed_tool_name(*pair) for pair in pairs]
