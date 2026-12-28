"""How stored transcript rows become the updates that replay them to an editor."""
from acp_adapter.history import _history_replay_updates
from agent.tool_dispatch_helpers import make_tool_result_message
from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND, CONTENT_REFUSED_NOTICE


def test_a_refused_row_projects_as_a_tagged_ask_and_its_notice():
    """Covers the projection only. A reopened editor does not show refused turns today: the store archives
    their rows and ``GatewayACPAgent._resume`` replays unarchived rows only."""
    updates = list(_history_replay_updates([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hello there."},
        {"role": "user", "content": "refused ask", "display_kind": CONTENT_REFUSED_DISPLAY_KIND},
    ]))
    assert [(u.session_update, u.content.text) for u in updates] == [
        ("user_message_chunk", "hello"), ("agent_message_chunk", "Hello there."),
        ("user_message_chunk", "refused ask"), ("agent_message_chunk", CONTENT_REFUSED_NOTICE)]
    tagged = [bool((u.field_meta or {}).get("hermes", {}).get("contentRefused")) for u in updates]
    assert tagged == [False, False, True, False]


def test_a_framed_read_replays_as_the_same_preview_as_a_plain_one():
    """The untrusted-data block is for the model: a reopened editor shows the file's lines, as it did live."""
    payload = '{"content": "1|first row of the page\\n2|second row of the page", "total_lines": 2}'
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "page.md"}'}}]}

    def preview(source):
        row = make_tool_result_message("read_file", payload, "c1", untrusted_source=source)
        assert ("untrusted_tool_result" in row["content"]) == bool(source)
        return [u.content for u in _history_replay_updates([call, row])][-1]

    assert "second row of the page" in str(preview(None))
    assert preview("web_extract") == preview(None)
