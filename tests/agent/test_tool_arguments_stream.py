"""Contract tests for opt-in tool-argument stream framing."""

from agent.tool_arguments_stream import ToolArgumentsDeltaStream


def _stream(events, enabled):
    return ToolArgumentsDeltaStream(
        session_id="session-1",
        turn_id="turn-1",
        is_enabled=enabled,
        plugin_id_for_tool=lambda name: "owner-plugin" if enabled(name) else None,
        emit=events.append,
    )


def test_opted_in_fragments_keep_order_offsets_identity_and_final_marker():
    events = []
    stream = _stream(events, lambda name: name == "show_blocks")
    first = '{"title":"'
    second = '🌱"}'

    # Some providers send argument bytes before the tool name is available.
    stream.feed(call_key="index:0", call_index=0, call_id=None, tool_name=None, fragment=first)
    stream.feed(call_key="index:0", call_index=0, call_id="call-1", tool_name="show_blocks", fragment=second)
    stream.finish("index:0")

    assert [event["fragment"] for event in events] == [first, second, ""]
    assert [event["offset"] for event in events] == [0, len(first.encode("utf-16-le")) // 2,
                                                      len((first + second).encode("utf-16-le")) // 2]
    assert all(event["session_id"] == "session-1" and event["turn_id"] == "turn-1" for event in events)
    assert all(event["call_key"] == "index:0" and event["tool_name"] == "show_blocks" for event in events)
    assert all(event["plugin_id"] == "owner-plugin" for event in events)
    assert events[0]["call_id"] == "call-1"  # late identity enriches buffered fragments
    assert events[-1]["final"] is True and events[-1]["aborted"] is False


def test_large_provider_fragment_is_emitted_as_bounded_ordered_frames():
    events = []
    stream = _stream(events, lambda name: name == "show_blocks")
    fragment = "x" * 40_000

    stream.feed(call_key="index:large", tool_name="show_blocks", fragment=fragment)
    stream.finish("index:large")

    data_frames = [event for event in events if not event["final"]]
    assert len(data_frames) == 3
    assert all(len(event["fragment"]) <= 16_384 for event in data_frames)
    assert "".join(event["fragment"] for event in data_frames) == fragment
    assert [event["offset"] for event in data_frames] == [0, 16_384, 32_768]


def test_pre_name_buffer_is_bounded_and_fails_closed():
    events = []
    stream = _stream(events, lambda name: name == "show_blocks")
    stream.feed(call_key="index:bounded", tool_name=None, fragment="x" * 70_000)
    stream.feed(call_key="index:bounded", tool_name="show_blocks", fragment="{}")
    stream.finish("index:bounded")

    assert events == []


def test_deferred_tool_call_streams_only_opted_inner_call_as_calls_envelope():
    events = []
    stream = _stream(events, lambda name: name == "show_blocks")
    first = '{"calls":[{"name":"show_blocks","arguments":{"blocks":['
    second = '{"type":"note","text":"first } { value"}]}}]}'

    stream.feed(call_key="index:4", call_index=4, call_id="call-deferred", tool_name="tool_call", fragment=first)
    stream.feed(call_key="index:4", call_index=4, call_id="call-deferred", tool_name="tool_call", fragment=second)
    stream.finish("index:4", call_id="call-deferred", tool_name="tool_call")

    argument_text = ''.join(event["fragment"] for event in events)
    assert argument_text == '{"calls":[{"name":"show_blocks","arguments":{"blocks":[{"type":"note","text":"first } { value"}]}}]}'
    assert all(event["tool_name"] == "show_blocks" for event in events)
    assert all(event["call_id"] == "call-deferred" for event in events)
    assert events[-1]["offset"] == len(argument_text.encode("utf-16-le")) // 2
    assert events[-1]["final"] is True and events[-1]["aborted"] is False


def test_deferred_mcp_tool_call_alias_streams_only_opted_inner_call():
    events = []
    stream = _stream(events, lambda name: name == "show_blocks")
    payload = '{"calls":[{"name":"show_blocks","arguments":{"blocks":[{"type":"note","text":"mcp"}]}}]}'

    stream.feed(call_key="index:mcp", call_index=0, call_id="call-mcp", tool_name="mcp__tool_call",
                fragment=payload)
    stream.finish("index:mcp", call_id="call-mcp", tool_name="mcp__tool_call")

    assert "".join(event["fragment"] for event in events) == payload
    assert all(event["tool_name"] == "show_blocks" for event in events)
    assert all(event["call_id"] == "call-mcp" for event in events)
    assert events[-1]["final"] is True and events[-1]["aborted"] is False


def test_deferred_tool_call_handles_late_tool_name_and_ignores_unregistered_inner_tool():
    events = []
    stream = _stream(events, lambda name: name == "show_blocks")
    stream.feed(call_key="index:5", call_index=5, call_id=None, tool_name=None,
                fragment='{"calls":[{"name":"show_')
    stream.feed(call_key="index:5", call_index=5, call_id="call-late", tool_name="tool_call",
                fragment='blocks","arguments":{"blocks":[{"type":"note","text":"late"}]}}]}')
    stream.finish("index:5", call_id="call-late", tool_name="tool_call")
    assert any(event["tool_name"] == "show_blocks" for event in events)
    assert events[0]["call_id"] == "call-late"

    ignored = []
    unregistered = _stream(ignored, lambda name: name == "show_blocks")
    raw = '{"calls":[{"name":"write_file","arguments":{"path":"x"}}]}'
    unregistered.feed(call_key="index:6", call_index=6, call_id="call-other", tool_name="tool_call", fragment=raw)
    unregistered.finish("index:6", tool_name="tool_call")
    assert ignored == []


def test_deferred_tool_call_abort_is_terminal_for_the_inner_tool():
    events = []
    stream = _stream(events, lambda name: name == "show_blocks")
    stream.feed(call_key="index:7", call_index=7, call_id="call-abort", tool_name="tool_call",
                fragment='{"calls":[{"name":"show_blocks","arguments":{"blocks":[{"type":"note"}')
    stream.finish("index:7", aborted=True, tool_name="tool_call")

    assert events[-1]["final"] is True and events[-1]["aborted"] is True
    assert events[-1]["call_id"] == "call-abort"


def test_non_opted_in_tool_emits_no_argument_or_terminal_events():
    events = []
    stream = _stream(events, lambda _name: False)

    stream.feed(call_key="index:2", call_index=2, call_id="call-2", tool_name="write_file", fragment='{"content":"secret"}')
    stream.finish_all()

    assert events == []


def test_abort_is_terminal_and_emitted_once():
    events = []
    stream = _stream(events, lambda name: name == "show_blocks")
    stream.feed(call_key="index:3", call_index=3, call_id="call-3", tool_name="show_blocks", fragment='{"blocks":[')

    stream.finish("index:3", aborted=True)
    stream.finish_all(aborted=True)

    assert len(events) == 2
    assert events[0]["offset"] == 0 and events[0]["final"] is False
    assert events[1]["offset"] == len('{"blocks":[')
    assert events[1]["fragment"] == "" and events[1]["final"] is True and events[1]["aborted"] is True
