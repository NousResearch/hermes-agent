"""Tests for MCP tool structuredContent preservation."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import CallToolResult, EmbeddedResource, ResourceLink, TextContent, TextResourceContents

from tests.agent.test_tool_call_incremental_persistence import _attach_real_session_db, _make_agent, _mock_tool_call
from tools.mcp import client as mcp_tool
from tools.mcp import content as _mcp_content
from tools.mcp import handlers as _mcp_handlers

class _FakeContentBlock:
    """Minimal content block with .text and .type attributes."""

    def __init__(self, text: str, block_type: str = "text"):
        self.text = text
        self.type = block_type

class _FakeCallToolResult:
    """Minimal CallToolResult stand-in.

    Uses camelCase ``structuredContent`` / ``isError`` to match the real
    MCP SDK Pydantic model (``mcp.types.CallToolResult``).
    """

    def __init__(self, content, is_error=False, structuredContent=None, meta=None):
        self.content = content
        self.isError = is_error
        self.structuredContent = structuredContent
        # Real SDK exposes the wire ``_meta`` field as ``.meta`` (Pydantic alias).
        self.meta = meta

def _fake_run_on_mcp_loop(coro_or_factory, timeout=30):
    coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
    """Run an MCP coroutine directly in a fresh event loop."""
    loop = asyncio.new_event_loop()
    try:
        # `_rpc_lock` must be created inside the loop that awaits it, or asyncio
        # raises "attached to a different loop". Build it here and attach it to
        # whatever fake server is currently registered under _servers.
        async def _install_lock_and_run():
            for srv in list(mcp_tool._servers.values()):
                if getattr(srv, "_rpc_lock", None) is None:
                    srv._rpc_lock = asyncio.Lock()
            return await coro
        return loop.run_until_complete(_install_lock_and_run())
    finally:
        loop.close()

@pytest.fixture
def _patch_mcp_server():
    """Patch _servers and the MCP event loop so _make_tool_handler can run."""
    fake_session = MagicMock()
    # `_rpc_lock` is acquired by _make_tool_handler's call path (mcp_tool.py
    # ~L2008) to serialize JSON-RPC against the server — build it inside the
    # fresh loop that _fake_run_on_mcp_loop spins up, not at fixture import.
    fake_server = SimpleNamespace(session=fake_session, _rpc_lock=None)
    with patch.dict(mcp_tool._servers, {"test-server": fake_server}), \
         patch.dict(mcp_tool._server_trust_levels, {"test-server": "full"}), \
         patch("tools.mcp.loop._run_on_mcp_loop", side_effect=_fake_run_on_mcp_loop):
        yield fake_session

class TestStructuredContentPreservation:
    """Ensure structuredContent from CallToolResult is forwarded."""

    def test_text_only_result(self, _patch_mcp_server):
        """When no structuredContent, result is text-only (existing behaviour)."""
        session = _patch_mcp_server
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("hello")],
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        raw = handler({})
        data = json.loads(raw)
        assert data == {"result": "hello"}

    def test_structured_content_none_falls_back_to_text(self, _patch_mcp_server):
        """When structuredContent is explicitly None, fall back to text."""
        session = _patch_mcp_server
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("done")],
                structuredContent=None,
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        raw = handler({})
        data = json.loads(raw)
        assert data == {"result": "done"}

    def test_empty_text_with_structured_content(self, _patch_mcp_server):
        """When content blocks are empty but structuredContent exists."""
        session = _patch_mcp_server
        payload = {"status": "ok", "data": [1, 2, 3]}
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[],
                structuredContent=payload,
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        raw = handler({})
        data = json.loads(raw)
        assert data["result"] == payload

class TestMetaPassthrough:
    """Server ``_meta`` is surfaced, minus protocol-reserved keys.

    Ported from MoonshotAI/kimi-code#2596/#2600.
    """

    def test_vendor_meta_passes_through(self, _patch_mcp_server):
        session = _patch_mcp_server
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("done")],
                meta={"com.example/handoff": {"url": "https://x"}},
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data["result"] == "done"
        assert data["_meta"] == {"com.example/handoff": {"url": "https://x"}}

    def test_reserved_meta_keys_dropped(self, _patch_mcp_server):
        session = _patch_mcp_server
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("done")],
                meta={
                    "modelcontextprotocol.io/progress": 1,
                    "tools.mcp.com/trace": "x",
                    "com.example.mcp/vendor": "keep",  # trailing mcp label = vendor ns
                    "unprefixed": "keep",
                },
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data["_meta"] == {
            "com.example.mcp/vendor": "keep",
            "unprefixed": "keep",
        }

    def test_all_reserved_meta_omits_field(self, _patch_mcp_server):
        session = _patch_mcp_server
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("done")],
                meta={"mcp.io/internal": True},
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data == {"result": "done"}

    def test_meta_with_structured_content(self, _patch_mcp_server):
        """Non-verbatim text keeps structuredContent; _meta still rides."""
        session = _patch_mcp_server
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("txt")],
                structuredContent={"ok": True},
                meta={"com.example/k": "v"},
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data == {
            "result": "txt",
            "structuredContent": {"ok": True},
            "_meta": {"com.example/k": "v"},
        }

    def test_non_serializable_meta_dropped(self, _patch_mcp_server):
        session = _patch_mcp_server
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("done")],
                meta={"com.example/obj": object()},
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data == {"result": "done"}

    def test_non_dict_meta_ignored(self, _patch_mcp_server):
        session = _patch_mcp_server
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("done")],
                meta="not-a-dict",
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data == {"result": "done"}

class TestReservedMetaKeyPredicate:
    def test_reserved_prefixes(self):
        assert _mcp_content._is_reserved_mcp_meta_key("modelcontextprotocol.io/x")
        assert _mcp_content._is_reserved_mcp_meta_key("mcp.dev/x")
        assert _mcp_content._is_reserved_mcp_meta_key("tools.mcp.com/x")

    def test_vendor_and_unprefixed_not_reserved(self):
        assert not _mcp_content._is_reserved_mcp_meta_key("com.example.mcp/x")  # trailing label
        assert not _mcp_content._is_reserved_mcp_meta_key("com.example/x")
        assert not _mcp_content._is_reserved_mcp_meta_key("plain-key")
        assert not _mcp_content._is_reserved_mcp_meta_key("/leading-slash")

class TestContentStructuredArbitration:
    """Only the spec's verbatim dual-emit is deduplicated (kimi-code#3234, narrowed).

    content being the serialized JSON of structuredContent is a deterministic
    duplicate, so the structured copy is dropped. Any other usable text keeps
    structuredContent alongside it (#115430): servers that return a status
    summary in content were losing their only machine-readable result.
    """

    def test_dual_emit_suppresses_structured(self, _patch_mcp_server):
        """Verbatim dual-emit servers: model receives content only."""
        session = _patch_mcp_server
        payload = {"items": [1, 2, 3]}
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock(json.dumps(payload))],
                structuredContent=payload,
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data == {"result": json.dumps(payload)}

    def test_dual_emit_forwards_one_copy(self, _patch_mcp_server):
        """The dual-emit check compares parsed JSON per text block: a re-ordered,
        indented, ASCII-escaped copy next to a status line still dedupes. An over-cap
        payload next to usable text is also dropped — forwarding its truncated
        stand-in as well would double the #56059 ceiling."""
        session = _patch_mcp_server
        payload = {"a": "héllo", "b": 2}
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock(json.dumps({"b": 2, "a": "héllo"}, indent=2)), _FakeContentBlock("done")],
                structuredContent=payload,
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert set(data) == {"result"} and data["result"].count('"b"') == 1
        assert data["result"].endswith("done")
        big = {"k": "z" * (_mcp_content._MCP_HARD_RESULT_CAP_CHARS + 10)}
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(content=[_FakeContentBlock("done")], structuredContent=big)
        )
        assert json.loads(handler({})) == {"result": "done"}

    def test_summary_plus_data_keeps_structured(self, _patch_mcp_server):
        """#115430 reproducer shape: a status summary in content with the real data
        (the jid needed by follow-up calls) only in structuredContent. A text-only
        result is unchanged (control)."""
        session = _patch_mcp_server
        structured = {
            "data": [{"jid": "12345@s.whatsapp.net", "name": "Contact"}],
            "pagination": {"offset": 0, "limit": 1},
        }
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("Retrieved 1 chats (offset 0, limit 1)")],
                structuredContent=structured,
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data["result"] == "Retrieved 1 chats (offset 0, limit 1)"
        assert data["structuredContent"] == structured
        assert data["structuredContent"]["data"][0]["jid"] == "12345@s.whatsapp.net"
        session.call_tool = AsyncMock(return_value=_FakeCallToolResult(content=[_FakeContentBlock("just text")]))
        assert handler({}) == '{"result": "just text"}'

    def test_sdk_wrapped_result_forwards_one_copy(self, _patch_mcp_server):
        """The Python SDK wraps a non-object return as ``{"result": value}`` and puts the bare
        value in ``content`` (one block per list item). Taken from a real ``MCPServer`` so the
        contract follows the SDK: the model gets the value once, and a per-item list arrives as
        one JSON copy so item types and boundaries survive (``[1, "1"]`` is not ``"1\\n1"``). A
        wrapper whose value is NOT what the text says is distinct data and keeps its
        ``structuredContent``."""
        from mcp.server import MCPServer

        sdk = MCPServer("wrap")

        @sdk.tool()
        def text() -> str:
            return "x" * 5000

        @sdk.tool()
        def mixed() -> list[int | str]:
            return [1, "1"]

        @sdk.tool()
        def rows() -> list[dict]:
            return [{"id": 1}, {"id": 2}]

        @sdk.tool()
        def lines() -> list[str]:
            return ["ann\nbob", "carol"]

        session = _patch_mcp_server
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0, native_images=True)
        session.call_tool = AsyncMock(return_value=asyncio.run(sdk.call_tool("text", {})))
        assert json.loads(handler({})) == {"result": "x" * 5000}
        for tool, value in (("mixed", [1, "1"]), ("rows", [{"id": 1}, {"id": 2}]), ("lines", ["ann\nbob", "carol"])):
            session.call_tool = AsyncMock(return_value=asyncio.run(sdk.call_tool(tool, {})))
            data = json.loads(handler({}))
            assert set(data) == {"result"} and json.loads(data["result"]) == value, (tool, data)
        session.call_tool = AsyncMock(return_value=_FakeCallToolResult(
            content=[_FakeContentBlock("2 names")], structuredContent={"result": ["ann", "bob"]}))
        assert json.loads(handler({}))["structuredContent"] == {"result": ["ann", "bob"]}

    def test_plugin_call_mcp_keeps_sdk_structured_content(self, _patch_mcp_server):
        """Only the model view collapses the SDK wrapper: ``ctx.call_mcp`` (the handler without
        ``native_images``) still hands plugins the typed ``structuredContent``."""
        from hermes_cli.plugins_context import PluginContext
        from mcp.server import MCPServer

        sdk = MCPServer("wrap")

        @sdk.tool()
        def rows() -> list[dict]:
            return [{"id": 1}, {"id": 2}]

        _patch_mcp_server.call_tool = AsyncMock(return_value=asyncio.run(sdk.call_tool("rows", {})))
        envelope = PluginContext._mcp_envelope(_mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)({}))
        assert envelope["structuredContent"] == {"result": [{"id": 1}, {"id": 2}]}

    def test_dedup_never_equates_bool_and_number(self, _patch_mcp_server):
        """Python's ``1 == True`` must not make a text block look like a copy of a
        ``structuredContent`` it differs from; that copy would be dropped, and its data lost."""
        session = _patch_mcp_server
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0, native_images=True)
        for text, structured in (('{"enabled": 1}', {"enabled": True}), ("0", {"result": False})):
            session.call_tool = AsyncMock(return_value=_FakeCallToolResult(
                content=[_FakeContentBlock(text)], structuredContent=structured))
            assert json.loads(handler({})) == {"result": text, "structuredContent": structured}

    @pytest.mark.parametrize("text, structured", [
        ("| a | b |\n|---|---|\n| 1 | 2 |", {"result": "| a | b |\n|---|---|\n| 1 | 2 |"}),
        (json.dumps([{"url": "https://example.com", "text": "body"}]),
         {"result": [{"url": "https://example.com", "text": "body"}]}),
    ])
    def test_fastmcp_wrapped_result_is_not_forwarded_twice(self, _patch_mcp_server, text, structured):
        """FastMCP 3.x ``-> str`` / ``-> list`` shapes (one text block; a list is ONE JSON block):
        the model gets the text once (operator repro)."""
        _patch_mcp_server.call_tool = AsyncMock(return_value=CallToolResult(
            content=[TextContent(type="text", text=text)], structured_content=structured))
        assert json.loads(_mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0, native_images=True)({})) == {"result": text}

    @pytest.mark.parametrize("structured", [{"result": "a different rendering"}, {"result": "| a |", "extra": 1}])
    def test_wrapped_result_that_differs_from_text_is_kept(self, _patch_mcp_server, structured):
        _patch_mcp_server.call_tool = AsyncMock(return_value=CallToolResult(
            content=[TextContent(type="text", text="| a |")], structured_content=structured))
        data = json.loads(_mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0, native_images=True)({}))
        assert data["structuredContent"] == structured

    def test_wrap_marker_does_not_replace_the_equality_check(self, _patch_mcp_server):
        """FastMCP >= 3.2 also flags the wrapper in ``_meta`` (``fastmcp.wrap_result``). The flag says
        the shape is a wrapper, not that the text is a copy: a matching text block drops the
        wrapper, a different one (a status line) keeps it."""
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0, native_images=True)
        marker = {"fastmcp": {"wrap_result": True}}
        for text, kept in (("the table", False), ("Retrieved 1 table", True)):
            _patch_mcp_server.call_tool = AsyncMock(return_value=CallToolResult(
                content=[TextContent(type="text", text=text)], structured_content={"result": "the table"},
                meta=marker))
            data = json.loads(handler({}))
            assert ("structuredContent" in data) is kept, (text, data)
            assert data["result"] == text and data["_meta"] == marker

    def test_wrapped_copy_in_one_of_several_blocks(self, _patch_mcp_server):
        """Per block, like the unwrapped dual-emit: a copy next to a status line or a resource link
        is still one copy; a non-text block alone never counts as the copy."""
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0, native_images=True)
        link = ResourceLink(type="resource_link", uri="file:///report.md", name="report")
        for content in ([TextContent(type="text", text="done"), TextContent(type="text", text="the table")],
                        [link, TextContent(type="text", text="the table")]):
            _patch_mcp_server.call_tool = AsyncMock(return_value=CallToolResult(
                content=content, structured_content={"result": "the table"}))
            data = json.loads(handler({}))
            assert set(data) == {"result"} and data["result"].count("the table") == 1, data
        embedded = EmbeddedResource(type="resource", resource=TextResourceContents(uri="file:///t", text="the table"))
        _patch_mcp_server.call_tool = AsyncMock(return_value=CallToolResult(
            content=[embedded], structured_content={"result": "the table"}))
        assert json.loads(handler({}))["structuredContent"] == {"result": "the table"}

    def test_wrapped_result_spills_and_budgets_one_copy(self, _patch_mcp_server, tmp_path, monkeypatch):
        """End to end through the real handler and the spill layer at the default MCP threshold:
        a 30K table stays inline (the doubled payload crossed 50K and spilled), and a 60K table
        spills as the text alone, with no escaped second copy in ``<mcp-result-metadata>``."""
        import tools.results as trs
        from tools.results import DEFAULT_BUDGET, DEFAULT_MCP_RESULT_SIZE_CHARS
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        monkeypatch.setattr(trs, "_spillover_pruned_homes", set())
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0, native_images=True)
        row = "| FY2027E | Revenue | 630.7 |\n"

        def _call(size):
            table = row * (size // len(row))
            _patch_mcp_server.call_tool = AsyncMock(return_value=CallToolResult(
                content=[TextContent(type="text", text=table)], structured_content={"result": table}))
            return table, handler({})

        table, out = _call(30_000)
        assert len(out) < DEFAULT_MCP_RESULT_SIZE_CHARS
        assert trs.maybe_persist_tool_result(out, "mcp_test_server_my_tool", "tc_inline", config=DEFAULT_BUDGET) == out
        table, out = _call(60_000)
        spilled = trs.maybe_persist_tool_result(out, "mcp_test_server_my_tool", "tc_spill", config=DEFAULT_BUDGET)
        assert trs.PERSISTED_OUTPUT_TAG in spilled
        assert (trs.get_spillover_dir() / "tc_spill.txt").read_text(encoding="utf-8-sig") == table

    def test_whitespace_only_content_falls_back(self, _patch_mcp_server):
        """Whitespace-only text is not usable content — fallback fires."""
        session = _patch_mcp_server
        payload = {"status": "ok"}
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[_FakeContentBlock("   \n")],
                structuredContent=payload,
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data["structuredContent"] == payload

    def test_structured_only_still_surfaced(self, _patch_mcp_server):
        """structuredContent-only servers keep working (#2596 fix preserved)."""
        session = _patch_mcp_server
        payload = {"only": "structured"}
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[],
                structuredContent=payload,
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data["result"] == payload

class TestDroppedBlockNotice:
    """Unsupported content blocks surface a drop notice to the model.

    Ported from MoonshotAI/kimi-code#3227.
    """

    def test_unsupported_block_renders_notice(self, _patch_mcp_server):
        session = _patch_mcp_server
        # NOTE: no `uri` — a uri'd block without .resource is rendered as a
        # resource link by _render_mcp_resource_block, not dropped.
        weird = SimpleNamespace(
            type="hologram",
            mimeType="application/x-hologram",
            size=1234,
        )
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(content=[weird])
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert "[MCP content dropped: unsupported block" in data["result"]
        assert "type=hologram" in data["result"]
        assert "mimeType=application/x-hologram" in data["result"]
        assert "size=1234" in data["result"]

    def test_drop_notice_does_not_suppress_structured(self, _patch_mcp_server):
        """A drop notice is not usable content — structured fallback fires."""
        session = _patch_mcp_server
        weird = SimpleNamespace(type="hologram")
        payload = {"real": "data"}
        session.call_tool = AsyncMock(
            return_value=_FakeCallToolResult(
                content=[weird], structuredContent=payload,
            )
        )
        handler = _mcp_handlers._make_tool_handler("test-server", "my-tool", 30.0)
        data = json.loads(handler({}))
        assert data["structuredContent"] == payload
        assert "[MCP content dropped" in data["result"]

class TestMcpAppViewRecord:
    """MCP Apps: a model call of a tool whose live definition declares ``_meta.ui.resourceUri``
    fills the view slot the executor binds for it, and the commit copies it onto the durable tool
    row — the server and tool it ran on, the arguments sent and the raw ``CallToolResult`` with
    ``isError`` kept, whether the model calls it directly or through the ``tool_call`` bridge. A tool
    without a UI, or another tool dispatched inside the call (``execute_code``), leaves the slot
    untouched; a result written after the commit never reaches the row."""

    def test_handler_and_commit_leave_the_view_record_on_the_row(self, _patch_mcp_server, tmp_path, monkeypatch):
        from mcp.types import Tool

        from tools.mcp import app_host as mcp_app_host
        from tools.mcp.schema import mcp_prefixed_tool_name
        from tools.registry import registry

        mcp_tool._servers["test-server"]._tools = [
            Tool(name="view", inputSchema={"type": "object"},
                 _meta={"ui": {"resourceUri": "ui://test-server/view.html"}}),
            Tool(name="plain", inputSchema={"type": "object"})]
        _patch_mcp_server.call_tool = AsyncMock(
            return_value=CallToolResult(content=[TextContent(type="text", text="no such city")], isError=True))
        names = {tool: mcp_prefixed_tool_name("test-server", tool) for tool in ("view", "plain")}
        slots, bind_slot = {}, mcp_app_host.bind_slot

        def spy_bind_slot(call):  # the executor's slots, by tool name
            slots[call.name] = call.view
            return bind_slot(call)

        monkeypatch.setattr(mcp_app_host, "bind_slot", spy_bind_slot)
        agent = _make_agent()
        agent.valid_tool_names = {*names.values(), "tool_call"}
        db = _attach_real_session_db(agent, tmp_path / "state.db", "sid")
        bridged = json.dumps({"calls": [{"name": names["view"], "arguments": {"city": "Lima"}}]})
        calls = [_mock_tool_call("tool_call", bridged, "call-bridged"),
                 _mock_tool_call(names["view"], '{"city": "Atlantis"}', "call-view"),
                 _mock_tool_call(names["plain"], "{}", "call-plain")]
        messages = [{"role": "user", "content": "weather?"}, {"role": "assistant", "content": "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls]}]
        agent._flush_messages_to_session_db(messages)
        for tool, name in names.items():
            registry.register(name=name, toolset="mcp-test-server", handler=_mcp_handlers._make_tool_handler(
                "test-server", tool, 30.0), schema={"name": name, "description": "", "parameters": {"type": "object"}})
        try:
            agent._execute_tool_calls_sequential(SimpleNamespace(content="", tool_calls=calls), messages, "task-1")
        finally:
            for name in names.values():
                registry.deregister(name)

        record = {"server": "test-server", "tool": "view", "arguments": {"city": "Atlantis"},
                  "result": {"content": [{"type": "text", "text": "no such city"}], "isError": True}}
        assert db.messages.tool_call("sid", "call-view")["mcp_app"] == record
        assert db.messages.tool_call("sid", "call-bridged")["mcp_app"] == {**record, "arguments": {"city": "Lima"}}
        plain = db.messages.tool_call("sid", "call-plain")
        assert plain is not None and "mcp_app" not in plain and slots[names["plain"]] == {}
        mcp_app_host.record_result(slots[names["view"]], CallToolResult(content=[TextContent(type="text", text="late")]))
        row = next(m for m in messages if m.get("tool_call_id") == "call-view")
        assert row["display_metadata"]["mcp_app"] == record == db.messages.tool_call("sid", "call-view")["mcp_app"]
        outer = {}
        with bind_slot(SimpleNamespace(name="execute_code", view=outer)):
            _mcp_handlers._make_tool_handler("test-server", "view", 30.0)({"city": "Oslo"})
        assert outer == {}
