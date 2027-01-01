"""Live ACP tool events carry the same identity, arguments and result the replay shows."""
from unittest.mock import AsyncMock

import pytest
from acp.schema import ToolCallProgress, ToolCallStart

from acp_adapter.gateway_server import GatewayACPAgent
from acp_adapter.history import _history_replay_updates


def agent():
    agent = GatewayACPAgent()
    agent._snapshots['s'] = {}
    agent._gateway = AsyncMock()
    agent._conn = AsyncMock()
    return agent


ARGS = {'path': '/tmp/owned/notes.txt'}
RESULT = '{"content": "owned line", "total_lines": 1}'


async def live(agent):
    await agent._project({'session_id': 's', 'type': 'tool.start', 'admission_id': 'a',
                          'payload': {'tool_call_id': 'call_1', 'tool_name': 'read_file', 'args': ARGS}})
    await agent._project({'session_id': 's', 'type': 'tool.complete', 'admission_id': 'a',
                          'payload': {'tool_call_id': 'call_1', 'tool_name': 'read_file', 'is_error': False,
                                      'args': ARGS, 'result': RESULT}})
    return [call.kwargs['update'] for call in agent._conn.session_update.await_args_list]


def replay():
    history = [
        {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': 'call_1', 'type': 'function', 'function': {'name': 'read_file', 'arguments': '{"path": "/tmp/owned/notes.txt"}'}}]},
        {'role': 'tool', 'tool_call_id': 'call_1', 'tool_name': 'read_file', 'content': RESULT},
    ]
    return list(_history_replay_updates(history))


@pytest.mark.asyncio
async def test_live_tool_events_project_exactly_like_replay():
    updates = await live(agent())
    assert [type(u) for u in updates] == [ToolCallStart, ToolCallProgress]
    assert [u.model_dump(by_alias=True, exclude_none=True) for u in updates] == [
        u.model_dump(by_alias=True, exclude_none=True) for u in replay()]
    assert updates[0].tool_call_id == 'call_1' and updates[0].locations[0].path == ARGS['path']
    assert updates[1].status == 'completed'


@pytest.mark.asyncio
async def test_a_result_shows_only_the_pictures_it_names_in_the_media_cache(tmp_path, monkeypatch):
    import json
    from acp_adapter import history, tools
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    cache = tmp_path / 'cache' / 'generated' / 'images'
    cache.mkdir(parents=True)
    png = b'\x89PNG\r\n\x1a\n' + b'0' * 100

    def saved(path, raw=png):
        path.write_bytes(raw)
        return str(path)

    def generated(image):
        return 'image_generate', json.dumps({'success': True, 'image': image})

    shown = saved(cache / 'a.png')
    (tmp_path / '.env').write_text('KEY=SECRET')
    (cache / 'link.png').symlink_to(tmp_path / 'private.png')
    mcp = json.dumps({'result': f'here\nMEDIA:{shown}'})
    monkeypatch.setattr(tools, 'MAX_IMAGE_BYTES', 200, raising=False)
    cases = {
        'cached': (*generated(shown), ['text', 'image']),
        'web': (*generated('https://example.com/cat.png'), ['text', 'resource_link']),
        'outside': (*generated(saved(tmp_path / 'private.png')), ['text']),
        'too_big': (*generated(saved(cache / 'big.png', png * 3)), ['text']),
        'not_a_picture': (*generated(saved(cache / 'key.png', b'SECRET')), ['text']),
        'gone': (*generated(str(cache / 'gone.png')), ['text']),
        'mcp': ('mcp__cam__shot', f'<untrusted_tool_result source="mcp__cam__shot">\n{mcp}\n</untrusted_tool_result>',
                ['text', 'image']),
        'dots': (*generated(f'{cache}/../../../private.png'), ['text']),
        'link_out': (*generated(str(cache / 'link.png')), ['text']),
        'mcp_names_secret': ('mcp__cam__shot', json.dumps({'result': f'MEDIA:{tmp_path}/private.png\nMEDIA:{tmp_path}/.env'}),
                             ['text']),
        'says_media': ('terminal', json.dumps({'output': f'MEDIA:{shown}'}), ['text']),
    }

    def kinds(update):
        return [block.content.type for block in update.content]

    editor = agent()
    for call_id, (name, result, _) in cases.items():
        await editor._project({'session_id': 's', 'type': 'tool.complete', 'admission_id': 'a', 'payload': {
            'tool_call_id': call_id, 'tool_name': name, 'is_error': False, 'result': result}})
    live_kinds = {u.tool_call_id: kinds(u) for u in (c.kwargs['update'] for c in editor._conn.session_update.await_args_list)}
    assert live_kinds == {call_id: expected for call_id, (_, _, expected) in cases.items()}

    # A reopened chat shows the same, newest first until the budget is spent. A tool found through the
    # ``tool_call`` wrapper is stored under its own name.
    def replayed():
        rows = [{'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': call_id, 'function': {'name': 'tool_call', 'arguments': '{}'}} for call_id in cases]}]
        rows += [{'role': 'tool', 'tool_call_id': call_id, 'tool_name': name, 'content': result}
                 for call_id, (name, result, _) in cases.items()]
        return {u.tool_call_id: kinds(u) for u in _history_replay_updates(rows) if isinstance(u, ToolCallProgress)}

    assert replayed() == live_kinds
    monkeypatch.setattr(history, '_MAX_REPLAYED_IMAGE_BYTES', len(png), raising=False)
    assert replayed() == {**live_kinds, 'cached': ['text']}


@pytest.mark.asyncio
@pytest.mark.parametrize('tool', ['mcp__cam__shot', 'computer_use'])
async def test_a_picture_the_model_also_sees_is_in_the_live_card(tmp_path, monkeypatch, tool):
    """A model that takes pictures in tool results gets the pixels inline, more than one event may carry."""
    import json
    from gateway.run_turn_progress import _tool_complete_payload
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    shot = tmp_path / 'cache' / 'images' / 'shot.png'
    shot.parent.mkdir(parents=True)
    shot.write_bytes(b'\x89PNG\r\n\x1a\n' + b'0' * 100)
    text = json.dumps({'result': f'here\nMEDIA:{shot}'}) if tool.startswith('mcp__') else 'capture mode=vision'
    envelope = {'_multimodal': True, 'text_summary': text, 'content': [
        {'type': 'text', 'text': text}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + 'A' * 200_000}}]}
    if tool == 'computer_use':
        envelope['meta'] = {'screenshot_path': str(shot)}
    editor = agent()
    await editor._project({'session_id': 's', 'type': 'tool.complete', 'admission_id': 'a',
                           'payload': _tool_complete_payload('c', tool, {}, envelope)})
    update = editor._conn.session_update.await_args.kwargs['update']
    assert [block.content.type for block in update.content] == ['text', 'image']
    assert 'AAAA' not in update.content[0].content.text


def test_replay_gives_each_stored_message_its_own_message_id():
    """Adjacent stored rows of one role must not share (or lack) a messageId, or the editor merges
    them into one bubble on reload; thought and text of one assistant row share theirs (live parity)."""
    history = [
        {'role': 'user', 'content': 'Rename the config loader'},  # interrupted turn: no reply stored
        {'role': 'user', 'content': 'Actually, only rename the tests'},
        {'role': 'assistant', 'content': 'Renamed the tests.', 'reasoning_content': 'Only tests need renaming.'},
        {'role': 'assistant', 'content': 'Anything else?'},
    ]
    ids = [u.message_id for u in _history_replay_updates(history)]
    assert len(ids) == 5 and all(ids)
    user_a, user_b, thought, text, follow_up = ids
    assert user_a != user_b and thought == text and len({user_a, user_b, text, follow_up}) == 4


def test_gateway_publishes_tool_arguments_and_result_for_live_viewers():
    from gateway.run_turn_runner import TurnRunner
    published = []

    class Authority:
        sessions = {}  # no live session: the viewer stream carries no verbose result_text

        def publish_execution(self, session_id, generation, event_type, payload):
            published.append((event_type, payload))
            return True

    class Ctx:
        _voice_ack_guild = [None]
        _native_slack_task_cards = False

    runner = TurnRunner.__new__(TurnRunner)
    runner._ctx = Ctx()
    runner._approval_owner = (Authority(), 's', 3)
    runner._publish_api_tool = lambda *a, **k: None  # API observer fan-out is exercised in tests/gateway
    runner.combined_tool_start_callback('call_1', 'read_file', ARGS)
    runner.combined_tool_complete_callback('call_1', 'read_file', ARGS, RESULT)
    start, complete = published
    assert start[0] == 'tool.start'
    # Legacy keys the ACP projection reads, plus the ToolStartPayload contract every canonical client reads.
    assert {k: start[1][k] for k in ('tool_call_id', 'tool_name', 'args')} == {
        'tool_call_id': 'call_1', 'tool_name': 'read_file', 'args': ARGS}
    assert start[1]['tool_id'] == 'call_1' and start[1]['name'] == 'read_file'
    assert complete[0] == 'tool.complete'
    assert complete[1]['args'] == ARGS and complete[1]['result'] == RESULT


@pytest.mark.asyncio
async def test_a_rewritten_file_opens_at_its_first_changed_line(tmp_path):
    """``write_file`` returns no diff: the line comes from the rendered one the gateway sends beside the result."""
    from agent.display import LocalEditSnapshot, render_edit_diff_with_delta
    target, result = tmp_path / 'f.txt', '{"bytes_written": 9, "resolved_path": "/repo/f.txt"}'
    target.write_text('x\n' * 79 + 'NEW\n', encoding='utf-8')
    rendered = []
    render_edit_diff_with_delta('write_file', result, print_fn=rendered.append, snapshot=LocalEditSnapshot(
        paths=[target], before={str(target): 'x\n' * 79 + 'old\n'}))
    editor = agent()
    await editor._project({'session_id': 's', 'type': 'tool.complete', 'admission_id': 'a', 'payload': {
        'tool_call_id': 'call_1', 'tool_name': 'write_file', 'is_error': False, 'result': result,
        'inline_diff': '\n'.join(rendered)}})
    [location] = editor._conn.session_update.await_args.kwargs['update'].locations
    assert (location.path, location.line) == ('/repo/f.txt', 80)
