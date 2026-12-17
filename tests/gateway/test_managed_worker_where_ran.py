"""A managed session's agent runs in a worker process, so the destinations it reached are observed there,
not in the gateway that answers ``session.where_ran``. The worker sends one snapshot before its result when
the owner asks, and the owner adds it to the session it verified: the receipt shows the work once, never
under a session the worker names, and an owner that did not ask receives no frame it would reject."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from agent import where_ran

ROOT = Path(__file__).resolve().parents[2]
# The worker's side of a turn: its agent ran under a physical id and a continuation id, spawned a
# subagent ('kid', linked to both, so reachable twice), then the worker sends its frames as execute() does.
CHILD = """
import json, os, sys
from agent import where_ran
from agent.managed_worker import WorkerChannel, send_where_ran
where_ran.note_model_call('phys', kind='planner', model='m', base_url='https://api.example.com/v1', ok=True, cost_usd=0.25)
where_ran.note_model_call('cont', kind='planner', model='m', base_url='https://api.example.com/v1', ok=False)
where_ran.note_tool_call('phys', 'terminal', 'local')
where_ran.note_model_call('kid', kind='planner', model='k', base_url='http://127.0.0.1:8080/v1', ok=True)
where_ran.link_child('phys', 'kid')
where_ran.link_child('cont', 'kid')
channel = WorkerChannel(os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0))
frame = {'policy': {'request_json': json.dumps({'where_ran_v1': True} if os.environ['ASK'] == '1' else {})}}
send_where_ran(channel, frame, ('phys', 'cont', 'kid'))
channel.send('result', result={'final_response': 'done'})
"""
MESSAGES = [{'role': 'user'}, {'role': 'assistant'}, {'role': 'tool'}]


def _run_worker(asked, session_id, tmp_path):
    from gateway.session_managed_worker import ManagedWorker, accept_where_ran
    env = {k: v for k, v in os.environ.items() if k != 'HERMES_HOME'} | {'ASK': '1' if asked else '0',
                                                                          'HOME': str(tmp_path)}
    process = subprocess.Popen([sys.executable, '-c', CHILD], cwd=ROOT, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    worker = ManagedWorker(process)

    async def owner_loop():  # execute_managed's frame handling for these two frames
        kinds = []
        while True:
            frame = await worker.next_frame(60, ack=30)
            kinds.append(frame['type'])
            if accept_where_ran(session_id, worker, frame, None):
                continue
            assert frame['type'] == 'result', frame
            return kinds
    try:
        return asyncio.run(owner_loop())
    finally:
        worker.close()


@pytest.mark.platforms("posix")
def test_worker_observations_reach_the_owner_session_once(tmp_path):
    owner_sid, sibling = 'owner-s1-' + tmp_path.name, 'owner-s2-' + tmp_path.name
    where_ran.note_tool_call(sibling, 'terminal', 'local')
    assert _run_worker(True, owner_sid, tmp_path) == ['where_ran', 'result']

    rec = where_ran.session_receipt(owner_sid, MESSAGES)
    steps = {(s.kind, s.name, s.host): s for s in rec.steps}
    assert rec.verdict is where_ran.Verdict.CLOUD and rec.unrecorded_model_calls == rec.unrecorded_tool_calls == 0
    planner = steps[('planner', 'm', 'api.example.com')]
    assert (planner.calls, planner.failed, planner.cost_usd) == (1, 1, 0.25)
    assert steps[('tools', 'local', '')].calls == 1
    assert steps[('subagent', 'k', '127.0.0.1')].calls == 1, 'a subagent reachable twice counts once'
    assert len(rec.steps) == 3
    # Scoped: the sibling session is untouched and the worker's own ids gain nothing in the owner.
    assert [s.calls for s in where_ran.receipt(sibling).steps] == [1]
    assert where_ran.receipt('phys').verdict is where_ran.Verdict.NOTHING

    # An owner that never asked (an older one rejects unknown frames) gets only the result.
    quiet = 'owner-quiet-' + tmp_path.name
    assert _run_worker(False, quiet, tmp_path) == ['result']
    assert where_ran.session_receipt(quiet, MESSAGES).verdict is where_ran.Verdict.UNKNOWN


def test_one_snapshot_per_execution_and_malformed_ones_add_nothing():
    from gateway.session_managed_worker import accept_where_ran
    from persistence.core.errors import AuthorityRefusal
    where_ran.note_tool_call('wr-src', 'web_search')
    snapshot = json.loads(json.dumps(where_ran.export_observations(['wr-src'])))
    worker = SimpleNamespace(where_ran_taken=False)
    assert accept_where_ran('wr-dst', worker, {'type': 'result'}, None) is False  # not its frame
    assert accept_where_ran('wr-dst', worker, {'type': 'where_ran', 'observations': snapshot}, None) is True
    with pytest.raises(AuthorityRefusal, match='invalid_worker_frame'):  # a second one in the same execution
        accept_where_ran('wr-dst', worker, {'type': 'where_ran', 'observations': snapshot}, None)
    bad = {**snapshot, 'steps': snapshot['steps'] + [{**snapshot['steps'][0], 'calls': -5}]}
    assert accept_where_ran('wr-bad', SimpleNamespace(where_ran_taken=False),
                            {'type': 'where_ran', 'observations': bad}, None) is True
    assert where_ran.receipt('wr-bad').verdict is where_ran.Verdict.NOTHING
    assert [(s.kind, s.calls) for s in where_ran.receipt('wr-dst').steps] == [('web', 1)]
