"""Exercise a scheduled turn with a real session stream and a synthetic model."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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
    live = SimpleNamespace(event_stream=stream, subscribers={'viewer': object()}, on_viewer=None)
    owner = object.__new__(SessionAuthority)
    owner.sessions = {'run': live}
    owner.executing = {'run': 7}
    agent = StreamDeliveryMixin()
    agent._stream_callback = None
    agent.stream_delta_callback = None

    def run(model, *args, **kwargs):
        # Shown to the viewer, never counted as delivered: the job's audience is its delivery target.
        assert not model._deliver_to_stream_callbacks('first')
        model.interim_assistant_callback('first', already_streamed=False)
        model.stream_delta_callback(None)  # already sealed by the interim
        model.tool_gen_callback('read_file')
        args = {'path': 'example.txt'}
        model.tool_start_callback('call1', 'read_file', args)
        model.tool_complete_callback('call1', 'read_file', args, 'ok')
        model.reasoning_callback('disabled')
        live.show_reasoning = True
        model.reasoning_callback('enabled')
        assert not model._deliver_to_stream_callbacks('done')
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

    # The connection drops: what it misses stays in the ring for its return, and a stale claim adds nothing.
    seen = stream.sequence
    stream.observers.clear()
    agent.tool_gen_callback('missed')
    assert [event['payload'] for event in stream.since(stream.epoch, seen)['events']] == [{'name': 'missed'}]
    owner.executing['run'] = 8
    agent.tool_gen_callback('late')
    assert stream.sequence == seen + 1


def _tool_first(text):
    """One response whose text follows its tool call, as some models write it."""
    import json
    call = {'index': 0, 'id': 'call_1', 'type': 'function', 'function': {'name': 'todo_list', 'arguments': '{}'}}
    deltas = [{'role': 'assistant', 'tool_calls': [call]}, *({'content': text[i:i + 5]} for i in range(0, len(text), 5))]
    chunks = [{'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]} for delta in deltas]
    chunks.append({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]})
    return ''.join(f'data: {json.dumps(dict(chunk, id="x", object="chat.completion.chunk", model="m"))}\n\n'
                   for chunk in chunks) + 'data: [DONE]\n\n'


@pytest.mark.parametrize('provider', ['custom', 'moa'])
def test_watching_a_run_never_changes_what_it_sends(provider, tmp_path, monkeypatch):
    """The real agent and wire: a run nobody opened, one watched from the start and one opened after its first
    step send the requests of a run with no session at all. Hidden thinking never reaches the viewer."""
    import json
    import re
    from cron.session_events import wire_cron_session_events
    from gateway.session_authority import LiveSession
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Raw, Text, ToolCall, write_hermes_home

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-fake-e2e')
    slot = f'{{provider: custom, model: {MODEL_ID}}}'
    step = '<think>secret plan</think>Now the wind.'

    def respond(record):
        body = record['body']
        if not body.get('tools'):
            return Text('advice')
        done = sum(m['role'] == 'tool' for m in body['messages'])
        if done == 1 and provider == 'custom':
            return Raw(body=_tool_first(step), content_type='text/event-stream')
        return ToolCall('todo_list', {}, text=['First the tides.', step][done]) if done < 2 else Text('Report.')

    with FakeLLMServer(respond, aux=respond) as model:  # one address: MoA caches its slots' route
        write_hermes_home(tmp_path, model.base_url, extra_config=(
            f'moa: {{default_preset: p, presets: {{p: {{reference_models: [{slot}], aggregator: {slot}}}}}}}\n'))

        def run(viewers):
            before = len(model.requests)
            agent = AIAgent(provider=provider, model='p' if provider == 'moa' else MODEL_ID, api_key='sk-fake-e2e',
                            base_url='moa://local' if provider == 'moa' else model.base_url, quiet_mode=True,
                            skip_context_files=True, skip_memory=True, enabled_toolsets=['todo'], max_iterations=5,
                            session_id='cron_job_20260101_000000')
            live = LiveSession(None, 'run')
            live.event_stream.turn_segments = (7, TurnSegments())
            owner = object.__new__(SessionAuthority)
            owner.sessions, owner.executing = {'run': live}, {'run': 7}
            if viewers == 'start':
                live.subscribers['viewer'] = object()
            if viewers is not None:
                wire_cron_session_events(agent, (owner, 'run', 'job', 'fire'), {'display': {'show_reasoning': False}})
            if viewers == 'midway':
                execute = agent._execute_tool_calls

                def join(*args, **kwargs):
                    if not live.subscribers:
                        live.subscribers['viewer'] = object()
                        live.on_viewer()
                    return execute(*args, **kwargs)
                monkeypatch.setattr(agent, '_execute_tool_calls', join)
            result = agent.run_conversation('Write the report.')
            assert result['final_response'] == 'Report.', result
            stream = live.event_stream
            events = stream.since(stream.epoch, 0)['events'] if stream.sequence else []
            # The stand-in numbers its tool calls across runs and each run times its own; everything else has to match.
            sent = [re.sub(r'"(id|tool_call_id)": "[^"]*"|Wall time: [\d.]+', r'"\1": ""', json.dumps(record['body'], sort_keys=True))
                    for record in model.requests[before:]]
            return sorted(sent), events

        plain, _ = run(None)
        assert len(plain) >= 3
        unopened, events = run('nobody')
        assert (unopened, events) == (plain, [])
        for viewers in ('start', 'midway'):
            sent, events = run(viewers)
            assert sent == plain, viewers
            shown = json.dumps(events)
            assert 'Now the wind.' in shown and 'tool.complete' in shown, viewers
            assert 'secret' not in shown and 'think' not in shown, viewers
            assert ('First the tides.' in shown) is (viewers == 'start')
