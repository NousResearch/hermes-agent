"""A standing goal keeps at most ONE continuation waiting per session and goal round (#167599).

Every turn the goal judge grades asks for a continuation. Turns that end while one is still
waiting (queued prompts, cron or Kanban wakes, process completions) used to stack one each,
so a chat showed several identical "[Continuing toward your standing goal]" turns in a row.
A continuation that has started is no longer waiting: its own judgment still queues the next.
Regression tests from the #167599 report (RafaelSantana0), extended to the successor and the
execution-time delegation gate.
"""
import asyncio
import json
from http.server import ThreadingHTTPServer
from pathlib import Path
import signal
import sqlite3
import threading
import time

import pytest

from tests.gateway.fixtures.local_recovery_probe import Model, child_env, daemon, rpc, websocket
from tests.gateway.test_goal_continuation_drain import (
    _DrainProbeAdapter, _slack_thread_source, hermes_home,
)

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
            with self.server.lock:
                self.server.continuations += 1
                first = self.server.continuations == 1
            self.server.blocked.set()
            (self.server.release if first else self.server.done).wait(60)
            content = 'CONTINUED'
        else:
            self.server.submitted.wait(30)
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


def _rows(home):
    with sqlite3.connect(f'file:{home / "state.db"}?mode=ro', uri=True) as db:
        return db.execute('SELECT request_id, status FROM session_admissions ORDER BY seq').fetchall()


@pytest.mark.platforms("linux")
def test_three_rounds_with_an_active_goal_leave_one_continuation(tmp_path):
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / 'state', tmp_path / 'user', tmp_path / 'work'
    home.mkdir(mode=0o700)
    user.mkdir()
    work.mkdir()
    peer = ThreadingHTTPServer(('127.0.0.1', 0), _AlwaysContinueModel)
    peer.submitted = threading.Event()
    peer.verdicts, peer.continuations, peer.lock = 0, 0, threading.Lock()
    peer.blocked, peer.release, peer.done = threading.Event(), threading.Event(), threading.Event()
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
            deadline = time.monotonic() + 90
            # The first continuation is running (blocked) and every round has run and been judged
            # (a drain may deliver rounds 2 and 3 as one turn).
            def settled():
                rows = dict(_rows(home))
                return all(rows.get(f'r{n}') == 'terminal' for n in (1, 2, 3))
            while not (peer.blocked.is_set() and settled()):
                assert time.monotonic() < deadline, (peer.blocked.is_set(), peer.verdicts, _rows(home))
                await asyncio.sleep(.2)
            out['rows'] = _rows(home)
            peer.release.set()  # the running continuation finishes: its judgment queues the next
            while peer.continuations < 2:
                assert time.monotonic() < deadline, _rows(home)
                await asyncio.sleep(.2)
            out['after'] = _rows(home)
            peer.done.set()
    try:
        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    finally:
        peer.release.set()
        peer.done.set()
        peer.shutdown()
        peer.server_close()
        thread.join(timeout=5)
    continuations = [(json.loads(r)[0], status) for r, status in out['rows'] if r.startswith('["goal-continuation"')]
    rounds = [r for r, _status in out['rows'] if r in ('r1', 'r2', 'r3')]
    assert rounds == ['r1', 'r2', 'r3'], out['rows']
    assert len(continuations) == 1, out['rows']
    # The started continuation did not block its own successor.
    assert len([r for r, _s in out['after'] if r.startswith('["goal-continuation"')]) == 2, out['after']


@pytest.mark.asyncio
@pytest.mark.usefixtures("hermes_home")
@pytest.mark.parametrize("revert", [False, True])
async def test_edit_retargets_waiting_wake_and_discards_old_verdict(revert):
    from types import SimpleNamespace
    from gateway.run import GatewayRunner
    from gateway.run_goals import goal_round_key
    from hermes_cli.goals import GoalManager

    runner = object.__new__(GatewayRunner)
    entry = SimpleNamespace(session_id="edit-queued")
    judging = GoalManager(entry.session_id)
    key = goal_round_key(judging.set("original"))
    event = runner._synthetic_prompt_event(_slack_thread_source(), judging.next_continuation_prompt())
    event._goal_round = key
    judging.add_gate("echo ok")
    with judging.unless_replaced():
        # A passing gate saves the turn before the verdict returns.
        judging.state.turns_used += 1
        assert judging._check_gates() is None
        GoalManager(entry.session_id).edit("revised", expected_title="original")
        if revert:
            GoalManager(entry.session_id).edit("original", expected_title="revised")
        judging.mark_done("old verdict")
        assert judging.superseded
        decision = judging.continue_after_edit({"verdict": "done"})
        assert decision and decision["should_continue"] and judging.state.turns_used == 1
    assert await runner._goal_continuation_is_current(event, entry)
    title = "original" if revert else "revised"
    assert event.text == decision["continuation_prompt"] and f"Goal: {title}" in event.text
    judging.add_gate("echo diagnostic && exit 1")
    failure = judging.evaluate_after_turn("work")
    event.text = failure["continuation_prompt"]
    assert "diagnostic" in event.text and "Exit code: 1" in event.text
    judging.edit("final", expected_title=title)
    assert await runner._goal_continuation_is_current(event, entry)
    assert event.text == failure["continuation_prompt"].replace(f"Goal: {title}", "Goal: final")
    judging.pause()
    judging.resume()
    assert not await runner._goal_continuation_is_current(event, entry)


@pytest.mark.asyncio
@pytest.mark.usefixtures("hermes_home")
async def test_messaging_fifo_keeps_one_continuation():
    """The messaging (adapter FIFO) path: three judged rounds while the first continuation still
    waits in the pending slot leave exactly one; at execution it does not run while a delegation
    of the session is still live."""
    from datetime import datetime
    from unittest.mock import MagicMock, patch
    import uuid

    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.run import GatewayRunner
    from gateway.session import SessionEntry, build_session_key
    from hermes_cli.goals import GoalManager

    src = _slack_thread_source()
    key = build_session_key(src)
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token="x")})
    entry = SessionEntry(session_key=key, session_id=f"goal-sess-{uuid.uuid4().hex[:8]}",
                         created_at=datetime.now(), updated_at=datetime.now(),
                         platform=Platform.SLACK, chat_type="channel")
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = entry
    runner.session_store._generate_session_key.return_value = key
    adapter = _DrainProbeAdapter()
    runner.adapters = {Platform.SLACK: adapter}
    GoalManager(entry.session_id).set("ship it")
    with patch("hermes_cli.goals.manager.judge_goal", return_value=("continue", "still needs work", False, None, False)):
        for n in (1, 2, 3):
            await runner._post_turn_goal_continuation(session_entry=entry, source=src, final_response=f"round {n}")
    waiting = [adapter._pending_messages.get(key), *(runner._overflow_queue(key) or ())]
    waiting = [event for event in waiting if event is not None]
    assert len(waiting) == 1, [event.text for event in waiting]
    assert waiting[0].text.startswith(CONTINUATION)
    with patch("hermes_cli.goals.count_active_delegations", return_value=1):
        assert not runner._goal_still_active_for_session(entry.session_id)
    assert runner._goal_still_active_for_session(entry.session_id)
