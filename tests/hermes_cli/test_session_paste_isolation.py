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


def _runtime(tmp_path, monkeypatch, session_id='first'):
    from queue import Queue
    from hermes_cli import cli_stream_mixin
    monkeypatch.setattr(cli, '_hermes_home', tmp_path)
    monkeypatch.setattr(cli_stream_mixin, 'COMPOSER_PASTES', set())
    monkeypatch.setattr('cli._cprint', MagicMock())
    c = object.__new__(cli.HermesCLI)
    c.session_id = session_id
    c._tui_paste_counter = 0
    c._attached_images = []
    c._agent_running = False
    c._pending_input = Queue()
    c.busy_input_mode = 'queue'
    c._tui_enter_inline_command = lambda *a: False
    c._tui_unwrap_input = lambda value: (value, False, False)
    c._typed_voice_stop = lambda _: False
    c._pending_resume_sessions = None
    c._should_exit = False
    c._sync_program_resume = MagicMock()
    c._app = MagicMock(is_running=False)
    c._turn_summary_begin = MagicMock()
    c._tui_after_turn = MagicMock()
    c._print_user_message_preview = MagicMock()
    c._console_print = MagicMock()
    c.chat = MagicMock()
    c._slash_metrics_surface = c._pending_agent_seed = c.agent = None
    c.config = {}
    c._title_session_id, c._session_db = session_id, MagicMock()
    return c


def test_pasted_prompt_queued_before_new_still_sends_its_text(tmp_path, monkeypatch):
    """The paste is confirmed in its own session; /new runs first and must not turn it back into a placeholder."""
    c = _runtime(tmp_path, monkeypatch)
    c.new_session = MagicMock(side_effect=lambda **kw: setattr(c, 'session_id', 'second'))
    placeholder = c._tui_collapse_paste('first line\nsecond line', 1, fallback=False)
    c._pending_input.put('/new now')  # entered first, still waiting when the paste is submitted
    buf, event = Buffer(), SimpleNamespace(app=MagicMock())
    buf.insert_text(placeholder)
    c._tui_submit_buffer(event, buf)  # asks to confirm
    c._tui_submit_buffer(event, buf)  # Enter again: sends
    for _ in range(c._pending_input.qsize()):
        c._tui_process_one_input(c._pending_input.get_nowait())
    assert c.session_id == 'second'
    c.chat.assert_called_once_with('first line\nsecond line', images=None, voice_input=False)


def test_goal_saves_the_pasted_text_not_the_placeholder(tmp_path, monkeypatch):
    from hermes_cli.goals import manager as goals
    c = _runtime(tmp_path, monkeypatch, session_id='paste-goal')
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id='paste-goal')
    mgr.set('old goal')
    c._session_manager = lambda *_: mgr
    placeholder = c._tui_collapse_paste('Add a feature\nverify: by hand', 1, fallback=False)
    c._tui_process_one_input('/goal ' + placeholder)
    assert mgr.state.goal == 'Add a feature\nverify: by hand'
