"""A finite turn (chat -q / -z / stream-json) must not ask a viewer for a skill's missing
secret: nobody is there to answer, so skill_view used to park the tool call for the full
SECRET_TIMEOUT_S (120 s) before returning the same "setup needed" note.

The same helper shape as tests/gateway/test_local_viewer_secret_prompt.py: a LOCAL turn with an
attached viewer peer, whose frames show whether a ``secret`` request was sent.
"""
import time
from types import SimpleNamespace

from gateway.config import Platform


class _Peer:
    def __init__(self):
        self.frames = []

    def write(self, frame):
        self.frames.append(frame)
        return True

    def close(self):
        pass


def _turn(platform):
    from gateway.session_events import SessionEvents
    events, peer = SessionEvents(), _Peer()
    events.fanout.attach(peer)
    authority = SimpleNamespace(sessions={'s1': SimpleNamespace(event_stream=events)})
    turn = SimpleNamespace(_approval_owner=(authority, 's1', 1),
                           _ctx=SimpleNamespace(source=SimpleNamespace(platform=platform)))
    return turn, peer


def test_finite_turn_skips_the_secret_prompt_and_returns_immediately(monkeypatch):
    from gateway.session_finite import finite_turn_scope
    from gateway.session_secret_prompt import secret_prompt_scope
    from tools.skills_tool_setup import _capture_required_environment_variables
    monkeypatch.setenv('HERMES_GATEWAY_SESSION', '1')
    monkeypatch.delenv('HERMES_INTERACTIVE', raising=False)
    turn, peer = _turn(Platform.LOCAL)
    started = time.monotonic()
    with finite_turn_scope(True):
        with secret_prompt_scope(turn, SimpleNamespace()):
            out = _capture_required_environment_variables('hab-skill', [{'name': 'HAB_KEY', 'prompt': 'p'}])
    assert time.monotonic() - started < 5
    assert peer.frames == []
    assert out['missing_names'] == ['HAB_KEY']


def test_interactive_local_turn_still_prompts(monkeypatch):
    """The guard is the finite flag alone: a normal local turn keeps its secret panel."""
    from gateway.session_secret_prompt import secret_prompt_scope
    from tools.skills_tool_setup import _capture_required_environment_variables
    import threading
    monkeypatch.setenv('HERMES_GATEWAY_SESSION', '1')
    monkeypatch.delenv('HERMES_INTERACTIVE', raising=False)
    turn, peer = _turn(Platform.LOCAL)
    out = {}
    with secret_prompt_scope(turn, SimpleNamespace()):
        from tools.context import propagate_context_to_thread
        worker = threading.Thread(target=propagate_context_to_thread(lambda: out.update(
            _capture_required_environment_variables('hab-skill', [{'name': 'HAB_KEY', 'prompt': 'p'}]))))
        worker.start()
        deadline = time.monotonic() + 5
        while not any(f.get('method') == 'secret' for f in peer.frames):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        from gateway.session_server_requests import resolve
        request = next(f for f in peer.frames if f.get('method') == 'secret')
        resolve({'jsonrpc': '2.0', 'id': request['id'], 'result': {'value': ''}})
        worker.join(5)
    assert out['missing_names'] == ['HAB_KEY'] and out['setup_skipped'] is True
