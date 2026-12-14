"""#167599 (RafaelSantana0): at most one continuation waiting per session.

Every turn the goal judge grades admits a continuation. Turns that end while one is still
waiting (queued prompts, cron or Kanban wakes, process completions) stack one each,
so a chat shows several identical "[Continuing toward your standing goal]" turns in a row.
"""
import asyncio
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import signal
import sqlite3
import threading

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.waiting import async_wait_until
from tests.gateway import test_goal_continuation_drain as drain

hermes_home = drain.hermes_home

CONTINUATION = '[Continuing toward your standing goal]'


class _AlwaysContinueModel(Model):
    """The judge always answers ``continue``; a continuation turn blocks until released, so the
    queue can be read while it is still the running turn."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        text = json.dumps(body.get('messages', []))
        last_user = next((m.get('content', '') for m in reversed(body.get('messages', []))
                          if m.get('role') == 'user'), '')
        if 'goal' in text.lower() and 'judge' in text.lower():
            with self.server.lock:
                self.server.verdicts += 1
            content = json.dumps({'done': False, 'reason': 'probe verdict: keep going'})
        elif CONTINUATION in str(last_user):
            self.server.blocked.set()
            self.server.release.wait(60)
            content = 'CONTINUED'
        else:
            assert self.server.submitted.wait(30)  # hold the first round until all three are committed
            content = 'ACK'
        message = {'role': 'assistant', 'content': content}
        if body.get('stream'):
            payload = ('data: ' + json.dumps({'id': 'j', 'choices': [
                {'index': 0, 'delta': message, 'finish_reason': 'stop'}]}) + '\n\ndata: [DONE]\n\n').encode()
            kind = 'text/event-stream'
        else:
            payload = json.dumps({'id': 'j', 'choices': [{'index': 0, 'message': message, 'finish_reason': 'stop'}],
                                  'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2}}).encode()
            kind = 'application/json'
        try:
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.mark.platforms("linux")
def test_three_rounds_with_an_active_goal_leave_one_continuation(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / 'state', tmp_path / 'user', tmp_path / 'work'
    home.mkdir(mode=0o700)
    user.mkdir()
    work.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), _AlwaysContinueModel)
    peer.verdicts, peer.lock = 0, threading.Lock()
    peer.blocked, peer.release = threading.Event(), threading.Event()
    peer.submitted = threading.Event()
    thread = threading.Thread(target=peer.serve_forever, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{peer.server_port}/v1'
    (home / 'config.yaml').write_text(json.dumps({
        'gateway': {'multiplex_profiles': False}, 'model': {'provider': 'custom', 'default': 'm', 'base_url': url},
        'display': {'busy_input_mode': 'queue'},
        'auxiliary': {'title_generation': {'enabled': False}}}))
    env = child_env()
    env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
               OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=url, PYTHONUNBUFFERED='1')
    out = {}

    async def probe(desc):
        async with websocket(home, desc) as ws:
            sid = (await rpc(ws, 'session.create', request_id='goal', source='tui', toolsets=[],
                             cwd=str(work)))['result']['session_id']
            await rpc(ws, 'slash.exec', session_id=sid, command='goal write the probe')
            for n in (1, 2, 3):  # three rounds back to back while the goal is active
                await rpc(ws, 'prompt.submit', session_id=sid, input_id=f'r{n}', text=f'round {n}')
            peer.submitted.set()
            # Serial execution: once the next model turn starts all three hooks have settled.
            await async_wait_until(lambda: peer.blocked.is_set() and peer.verdicts >= 3,
                                   timeout=90, what='first continuation running after three verdicts')
            with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
                out['rows'] = db.execute(
                    'SELECT request_id, status FROM session_admissions ORDER BY seq').fetchall()
            peer.release.set()
    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    finally:
        peer.submitted.set()
        peer.release.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    continuations = [(json.loads(r)[0], status) for r, status in out['rows'] if r.startswith('["goal-continuation"')]
    rounds = [r for r, _status in out['rows'] if r in ('r1', 'r2', 'r3')]
    assert rounds == ['r1', 'r2', 'r3'], out['rows']
    assert continuations == [('goal-continuation', 'started')], continuations


@pytest.mark.asyncio
@pytest.mark.usefixtures("hermes_home")
async def test_messaging_fifo_keeps_one_continuation():
    """The messaging (adapter FIFO) path: three judged rounds while the first continuation still
    waits in the pending slot leave exactly one."""
    from datetime import datetime
    from unittest.mock import MagicMock, patch
    import uuid

    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.run import GatewayRunner
    from gateway.session import SessionEntry, build_session_key
    from hermes_cli.goals import GoalManager

    src = drain._slack_thread_source()
    key = build_session_key(src)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token="x")})
    entry = SessionEntry(session_key=key, session_id=f"goal-sess-{uuid.uuid4().hex[:8]}",
                         created_at=datetime.now(), updated_at=datetime.now(),
                         platform=Platform.SLACK, chat_type="channel")
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = entry
    runner.session_store._generate_session_key.return_value = key
    adapter = drain._DrainProbeAdapter()
    runner.adapters = {Platform.SLACK: adapter}
    GoalManager(entry.session_id).set("ship it")
    with patch("hermes_cli.goals.manager.judge_goal", return_value=("continue", "still needs work", False, None, False)):
        for n in (1, 2, 3):
            await runner._post_turn_goal_continuation(session_entry=entry, source=src, final_response=f"round {n}")
    waiting = [adapter._pending_messages.get(key), *(runner._overflow_queue(key) or ())]
    waiting = [event for event in waiting if event is not None]
    assert len(waiting) == 1, [event.text for event in waiting]
    assert waiting[0].text.startswith(CONTINUATION)


@pytest.mark.usefixtures("hermes_home")
def test_gate_added_during_judgment_still_has_to_run(monkeypatch):
    from hermes_cli.goals import manager as goals

    mgr = goals.GoalManager("new-gate")
    mgr.set("finish the checks")

    def judge(*args, **kwargs):
        goals.GoalManager(mgr.session_id).add_gate("check-release")
        return "done", "looked good", False, None, False

    monkeypatch.setattr(goals, "judge_goal", judge)
    with mgr.unless_replaced():
        decision = mgr.evaluate_after_turn("ready")
    saved = goals.load_goal(mgr.session_id)
    assert saved is not None and [gate.command for gate in saved.gates] == ["check-release"]
    assert saved.status == "active" and decision["should_continue"]
