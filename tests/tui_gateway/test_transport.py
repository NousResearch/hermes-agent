import json
import logging

from tui_gateway.transport import serialize_frame


def test_serialize_frame_escapes_line_separator_codepoints():
    frame = serialize_frame({"id": "x", "message": "a\u2028b\u2029c"}, "test", logging.getLogger(__name__))

    assert "\u2028" not in frame
    assert "\u2029" not in frame
    assert json.loads(frame)["message"] == "a\u2028b\u2029c"


def test_serialize_frame_escapes_line_separators_in_error_fallback():
    class _Sep:
        pass

    _Sep.__name__ = "Weird\u2028Type"
    frame = serialize_frame({"id": "x", "message": _Sep()}, "test", logging.getLogger(__name__))

    assert "\u2028" not in frame
    assert "\u2029" not in frame
    assert json.loads(frame)["error"]["code"] == -32603


def test_stamped_session_event_escapes_line_separators():
    from tui_gateway.event_replay import _stamp_event

    line = _stamp_event({"jsonrpc": "2.0", "method": "event", "params": {
        "session_id": "sep", "type": "message.complete", "payload": {"text": "a\u2028b\u2029c"}}})

    assert "\u2028" not in line and "\u2029" not in line
    assert json.loads(line)["params"]["payload"]["text"] == "a\u2028b\u2029c"
