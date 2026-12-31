from types import SimpleNamespace
from unittest.mock import MagicMock
from prompt_toolkit.buffer import Buffer
import cli


def test_session_pastes(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, '_hermes_home', tmp_path)
    def session():
        c = object.__new__(cli.HermesCLI)
        c._tui_paste_counter = 0
        c._attached_images = []
        c._agent_running = False
        c._pending_input = MagicMock()
        c._tui_enter_inline_command = lambda *a: False
        return c
    a, b = session(), session()
    one = a._tui_collapse_paste('//@version=6\n' * 1319, 1319, fallback=False)
    two = b._tui_collapse_paste('other\n' * 6, 6, fallback=True)
    assert one != two
    assert a._expand_paste_references(one) == '//@version=6\n' * 1319
    assert b._expand_paste_references(one) == one
    a.session_id = 'new-session'
    assert a._expand_paste_references(one) == one
    a.session_id = None
    buf = Buffer()
    event = SimpleNamespace(app=MagicMock())
    buf.insert_text('do this ' + one)
    a._tui_submit_buffer(event, buf)
    a._pending_input.put.assert_not_called()
    buf.insert_text(' changed')
    a._tui_submit_buffer(event, buf)
    a._pending_input.put.assert_not_called()
    a._tui_submit_buffer(event, buf)
    a._pending_input.put.assert_called_once()
    buf.insert_text('ordinary prompt')
    a._tui_submit_buffer(event, buf)
    assert a._pending_input.put.call_count == 2
