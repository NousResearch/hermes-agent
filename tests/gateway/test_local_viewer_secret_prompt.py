"""A local viewer's turn asks for a skill's missing env var through main's masked secret panel
(``secret`` server→client request), and the gateway saves the answer in the profile ``.env``. Before,
a gateway surface only returned the "secure secret entry is not available" hint."""
import threading
import time
from types import SimpleNamespace

import pytest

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


def _wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _answer_when_asked(peer, value):
    from gateway.session_server_requests import resolve
    _wait_for(lambda: any(f.get('method') == 'secret' for f in peer.frames))
    request = next(f for f in peer.frames if f.get('method') == 'secret')
    resolve({'jsonrpc': '2.0', 'id': request['id'], 'result': {'value': value}})
    return request


def test_local_viewer_turn_prompts_and_saves_the_secret(monkeypatch):
    from gateway.session_secret_prompt import secret_prompt_scope
    from tools.skills_tool_setup import _capture_required_environment_variables
    saved = []
    from hermes_cli import config
    monkeypatch.setattr(config, 'save_env_value_secure',
                        lambda key, value: saved.append((key, value)) or {'success': True, 'stored_as': key,
                                                                          'validated': False})
    monkeypatch.setenv('HERMES_GATEWAY_SESSION', '1')  # a gateway surface: the hint path before this fix
    monkeypatch.delenv('HERMES_INTERACTIVE', raising=False)
    turn, peer = _turn(Platform.LOCAL)
    out = {}
    with secret_prompt_scope(turn, SimpleNamespace()):
        # A tool worker thread, started the way the agent starts them (context propagated).
        from tools.context import propagate_context_to_thread
        worker = threading.Thread(target=propagate_context_to_thread(lambda: out.update(
            _capture_required_environment_variables('hab-skill', [{'name': 'HAB_KEY', 'prompt': 'Enter the key'}]))))
        worker.start()
        request = _answer_when_asked(peer, 'sekrit')
        worker.join(5)
    assert request['params'] == {'session_id': 's1', 'env_var': 'HAB_KEY', 'prompt': 'Enter the key',
                                 'metadata': {'skill_name': 'hab-skill'}}
    from tui_gateway.contracts.registry import SERVER_REQUESTS, validate_params
    assert validate_params(SERVER_REQUESTS['secret'], request['params'])[1] is None
    assert saved == [('HAB_KEY', 'sekrit')]
    assert out['missing_names'] == [] and out['gateway_setup_hint'] is None
    assert not any('sekrit' in repr(f) for f in peer.frames)


def test_skipped_secret_stays_missing(monkeypatch):
    from gateway.session_secret_prompt import secret_prompt_scope
    from tools.skills_tool_setup import _capture_required_environment_variables
    turn, peer = _turn(Platform.LOCAL)
    out = {}
    with secret_prompt_scope(turn, SimpleNamespace()):
        # A tool worker thread, started the way the agent starts them (context propagated).
        from tools.context import propagate_context_to_thread
        worker = threading.Thread(target=propagate_context_to_thread(lambda: out.update(
            _capture_required_environment_variables('hab-skill', [{'name': 'HAB_KEY', 'prompt': 'Enter the key'}]))))
        worker.start()
        _answer_when_asked(peer, '')
        worker.join(5)
    assert out['missing_names'] == ['HAB_KEY'] and out['setup_skipped'] is True


@pytest.mark.parametrize('platform', [Platform.TELEGRAM])
def test_messaging_turn_keeps_the_unsupported_hint(monkeypatch, platform):
    from gateway.session_secret_prompt import secret_prompt_scope
    from tools.skills_tool_setup import _capture_required_environment_variables
    monkeypatch.setenv('HERMES_GATEWAY_SESSION', '1')
    monkeypatch.delenv('HERMES_INTERACTIVE', raising=False)
    turn, peer = _turn(platform)
    with secret_prompt_scope(turn, SimpleNamespace()):
        out = _capture_required_environment_variables('hab-skill', [{'name': 'HAB_KEY', 'prompt': 'p'}])
    assert out['gateway_setup_hint'] and peer.frames == []


# --- Portal secret intake (delivery="portal_intake") ------------------------------------------------

PORTAL_VALUE = 'sk-portal-CANARY-51e0'


@pytest.fixture
def portal(monkeypatch):
    from tests.gateway._portal_intake_fake import FakePortal, trust_portal
    p = FakePortal()
    trust_portal(monkeypatch, p)
    yield p
    p.close()


def _intake_in_worker(turn, payload, out, **kw):
    from gateway.session_portal_secret_intake import deliver_portal_secret_intake, portal_secret_intake_scope
    from tools.context import propagate_context_to_thread
    scope = portal_secret_intake_scope(turn, SimpleNamespace(_interrupt_requested=False))
    scope.__enter__()
    worker = threading.Thread(target=propagate_context_to_thread(
        lambda: out.update(deliver_portal_secret_intake(payload, **kw))), daemon=True)
    worker.start()
    return scope, worker


def test_portal_intake_posts_the_answer_to_portal_and_never_writes_the_env(portal, monkeypatch, caplog):
    import logging
    from hermes_cli import config
    monkeypatch.setattr(config, 'save_env_value_secure', lambda *a, **k: pytest.fail('portal intake wrote .env'))
    caplog.set_level(logging.DEBUG)
    intent, payload = portal.mint()
    turn, peer = _turn(Platform.LOCAL)
    out = {}
    scope, worker = _intake_in_worker(turn, payload, out, env_name='OPENAI_API_KEY', purpose='Model access',
                                      hint='Settings > API keys')
    request = _answer_when_asked(peer, PORTAL_VALUE)
    worker.join(5)
    scope.__exit__(None, None, None)
    assert request['params'] == {'session_id': 's1', 'env_var': 'OPENAI_API_KEY',
                                 'prompt': 'Model access\nSettings > API keys', 'delivery': 'portal_intake',
                                 'target_label': 'Portal Secrets Plane (127.0.0.1)'}
    from tui_gateway.contracts.registry import SERVER_REQUESTS, validate_params
    assert validate_params(SERVER_REQUESTS['secret'], request['params'])[1] is None
    assert intent.values == [PORTAL_VALUE]
    assert out['stored'] is True and out['stored_version'] == intent.stored_version and out['status'] == 'stored'
    for leak in (PORTAL_VALUE, intent.token):
        assert leak not in repr(out) and leak not in caplog.text and not any(leak in repr(f) for f in peer.frames)


def test_portal_intake_skip_stores_nothing(portal):
    intent, payload = portal.mint()
    turn, peer = _turn(Platform.LOCAL)
    out = {}
    scope, worker = _intake_in_worker(turn, payload, out, env_name='OPENAI_API_KEY')
    _answer_when_asked(peer, '')
    worker.join(5)
    scope.__exit__(None, None, None)
    assert out['status'] == 'skipped' and out['stored'] is False
    assert intent.values == [] and not any(r['method'] == 'POST' for r in portal.requests)


def test_portal_intake_replay_reports_portal_refusal(portal):
    intent, payload = portal.mint()
    intent.status = 'stored'  # the link was already used
    turn, peer = _turn(Platform.LOCAL)
    out = {}
    scope, worker = _intake_in_worker(turn, payload, out, env_name='OPENAI_API_KEY')
    _answer_when_asked(peer, PORTAL_VALUE)
    worker.join(5)
    scope.__exit__(None, None, None)
    assert out['status'] == 'failed' and out['error'] == 'already_used' and PORTAL_VALUE not in repr(out)


@pytest.mark.parametrize('expiry', ['tool_deadline', 'turn_end'])
def test_expired_portal_intake_withdraws_its_prompt_and_never_posts_a_late_answer(portal, expiry):
    """The executor's deadline raises the tool worker's interrupt bit while the turn (and its intake scope)
    goes on; the turn's end closes the scope. Either way the masked prompt is withdrawn at once and an
    answer sent afterwards is refused, never posted to Portal."""
    from gateway.session_server_requests import open_requests, resolve
    from tools.context import set_interrupt
    intent, payload = portal.mint()
    turn, _peer = _turn(Platform.LOCAL)
    events = turn._approval_owner[0].sessions['s1'].event_stream
    out = {}
    scope, worker = _intake_in_worker(turn, payload, out, env_name='OPENAI_API_KEY')
    _wait_for(lambda: open_requests(events, 's1'))
    request = open_requests(events, 's1')[0]
    if expiry == 'tool_deadline':
        set_interrupt(True, worker.ident)
    else:
        scope.__exit__(None, None, None)
    try:
        worker.join(5)
        assert not worker.is_alive() and open_requests(events, 's1') == []
        assert resolve({'jsonrpc': '2.0', 'id': request['id'], 'result': {'value': PORTAL_VALUE}}) is False
    finally:
        set_interrupt(False, worker.ident)
        if expiry == 'tool_deadline':
            scope.__exit__(None, None, None)
    assert out['status'] == 'cancelled' and out['delivered'] is True and out['stored'] is False
    assert intent.values == [] and not any(r['method'] == 'POST' for r in portal.requests)


@pytest.mark.parametrize('ending, status, delivered', [
    ('timeout', 'timed_out', True), ('no_viewer', 'no_viewer', False), ('stop', 'cancelled', True),
    ('declined', 'no_viewer', False), ('unsupported', 'no_viewer', False)])
def test_portal_intake_reports_how_an_unanswered_prompt_ended(portal, monkeypatch, ending, status, delivered):
    import gateway.session_portal_secret_intake as intake
    from gateway.session_server_requests import open_requests
    monkeypatch.setattr(intake, 'INTAKE_TIMEOUT_S', 0.5 if ending == 'timeout' else 30)
    intent, payload = portal.mint()
    turn, peer = _turn(Platform.LOCAL)
    events = turn._approval_owner[0].sessions['s1'].event_stream
    if ending == 'no_viewer':
        events.fanout.detach(peer)
    out = {}
    agent = SimpleNamespace(_interrupt_requested=False)
    with intake.portal_secret_intake_scope(turn, agent):
        from tools.context import propagate_context_to_thread
        worker = threading.Thread(target=propagate_context_to_thread(
            lambda: out.update(intake.deliver_portal_secret_intake(payload, env_name='OPENAI_API_KEY'))), daemon=True)
        worker.start()
        if ending in ('declined', 'unsupported'):
            from gateway.session_server_requests import NOT_SHOWN_CODE, resolve
            _wait_for(lambda: peer.frames)
            code = NOT_SHOWN_CODE if ending == 'declined' else -32601
            assert resolve({'id': peer.frames[0]['id'], 'error': {'code': code}}, transport=peer)
        if ending == 'stop':
            _wait_for(lambda: open_requests(events, 's1'))
            agent._interrupt_requested = True
        worker.join(5)
    assert (out['status'], out['delivered'], out['stored']) == (status, delivered, False)
    assert intent.values == [] and open_requests(events, 's1') == []
    assert peer.frames == [] if ending == 'no_viewer' else peer.frames[0]['method'] == 'secret'


def test_portal_intake_frame_without_delivery_stays_backward_compatible():
    from pydantic import ValidationError
    from tui_gateway.contracts.registry import SERVER_REQUESTS, validate_params
    assert validate_params(SERVER_REQUESTS['secret'], {'session_id': 's', 'env_var': 'X', 'prompt': 'p'})[1] is None
    model = SERVER_REQUESTS['secret'].params
    assert model.model_validate({'session_id': 's', 'env_var': 'X', 'prompt': 'p'}).delivery is None
    with pytest.raises(ValidationError):
        model.model_validate({'session_id': 's', 'env_var': 'X', 'prompt': 'p', 'delivery': 'elsewhere'})


def test_portal_intake_fields_reach_the_desktop_and_tui_contract():
    """Desktop (``store/prompts.ts`` ``SecretRequest.delivery/targetLabel``) and the TUI (``SecretReq``) map
    these two fields of the generated contract; a regenerated contract without them would silently drop the
    Portal destination from both masked prompts."""
    import re
    from pathlib import Path
    generated = (Path(__file__).resolve().parents[2] / 'apps/shared/src/gateway-contract.generated.ts').read_text()
    block = re.search(r'export interface SecretRequestParams \{(.*?)\n\}', generated, re.DOTALL)
    assert block is not None
    assert "delivery?: 'local_env' | 'portal_intake' | null" in block.group(1)
    assert 'target_label?: string | null' in block.group(1)
