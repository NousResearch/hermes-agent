"""Exercise a scheduled turn with a real session stream and a synthetic model."""
from types import SimpleNamespace
from unittest.mock import Mock

from agent.stream_delivery import StreamDeliveryMixin
from cron import scheduler, scheduler_session_cleanup
from gateway import session_cron
from gateway.session_authority import SessionAuthority
from gateway.session_events import SessionEvents
from tui_gateway.stream_segments import TurnSegments


def test_cron_publishes_progress_before_returning_final_delivery(monkeypatch):
    stream = SessionEvents()
    frames = []
    stream.observers.add(frames.append)
    stream.turn_segments = (7, TurnSegments())
    live = SimpleNamespace(event_stream=stream)
    owner = object.__new__(SessionAuthority)
    owner.sessions = {'run': live}
    owner.executing = {'run': 7}
    agent = StreamDeliveryMixin()
    agent._stream_callback = None
    agent.stream_delta_callback = None

    def run(model, *args, **kwargs):
        assert model._deliver_to_stream_callbacks('first')
        model.interim_assistant_callback('first', already_streamed=True)
        model.stream_delta_callback(None)  # already sealed by the interim
        model.tool_gen_callback('read_file')
        args = {'path': 'example.txt'}
        model.tool_start_callback('call1', 'read_file', args)
        model.tool_complete_callback('call1', 'read_file', args, 'ok')
        model.reasoning_callback('disabled')
        live.show_reasoning = True
        model.reasoning_callback('enabled')
        assert model._deliver_to_stream_callbacks('done')
        model.stream_delta_callback(None)
        return {'final_response': 'done', 'completed': True}

    config = {'display': {'show_reasoning': False}}
    scope = SimpleNamespace(enter=lambda: None, workdir=None, task_id='task')
    setup = SimpleNamespace(model='test', blocked=None, fallback_notice=None)
    for name, value in {
        '_prepare_job_prompt': (None, 'test'),
        '_CronRunScope': scope,
        '_reload_dotenv_and_publish_delivery_target': None,
        '_load_cron_job_config': SimpleNamespace(cfg=config, model='test'),
        '_resolve_cron_agent_setup': setup,
        '_open_cron_session_db': None,
        '_construct_cron_agent': agent,
        '_FireAudit': Mock(),
    }.items():
        monkeypatch.setattr(scheduler, name, Mock(return_value=value))
    monkeypatch.setattr(scheduler, '_run_agent_with_watchdog', run)
    monkeypatch.setattr(scheduler_session_cleanup, 'finish_cron_run', Mock())
    job = {'id': 'job', 'name': 'test', 'prompt': 'test', 'schedule': {'kind': 'once'}}
    token = session_cron.bind_execution(owner, 'run', 'job', 'fire')
    try:
        ok, _, final, error = scheduler.run_job(job, execution_id='fire')
    finally:
        session_cron._execution.reset(token)
    assert ok, error
    assert final == 'done'
    events = [frame['params'] for frame in frames]
    assert all(event['session_id'] == 'run' for event in events)
    assert [event['type'] for event in events] == [
        'message.delta', 'message.interim', 'tool.generating', 'tool.start', 'tool.complete',
        'reasoning.delta', 'message.delta', 'message.delta',
    ]
    payloads = [event['payload'] for event in events]
    assert payloads[0]['turn_id'] == payloads[6]['turn_id']
    assert payloads[1]['already_streamed']
    assert payloads[3]['tool_id'] == payloads[4]['tool_id'] == 'call1'
    assert payloads[5]['text'] == 'enabled'
    assert payloads[7]['text'] is None

    # No viewer means no delivery credit, even though the stream can still replay.
    stream.observers.clear()
    assert not agent._deliver_to_stream_callbacks('unattended')
    stream.observers.add(frames.append)
    owner.executing['run'] = 8
    agent.tool_gen_callback('late')
    assert not agent._deliver_to_stream_callbacks('late')
    assert len(frames) == len(events)
