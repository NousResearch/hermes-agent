"""What a ``deliver: github_comment`` route posts when a run goes wrong: the model's own words, then one
neutral line, and never the runtime's or the provider's text.

Signed deliveries go through the real gateway runner, webhook adapter and agent loop. Only the wire ends are
stand-ins: a model server on loopback and a ``gh`` that records the comment it was asked to post.
"""
import asyncio
import hashlib
import hmac
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

LEAK = 'org acme-internal at gw-7.corp.internal request_id=req_9f3'
COPY = f'The provider rejected your API key. Provider said: {LEAK}'
FIRST, SECOND = 'Two bugs: a null deref in foo(), ', 'and an off-by-one in bar().'
REVIEW = FIRST + SECOND
QUOTING = 'HTTP 401 handling in retry.py never re-raises.'
NEUTRAL = ('⚠️ This automated run failed before it could finish. '
           'Whoever runs this bot can find the cause in its gateway log.')
KEPT = f'{REVIEW}\n\n{NEUTRAL}'


@pytest.fixture(scope='module')
def posted(tmp_path_factory):
    """``posted(mode)``: the outcome of every scenario of one gateway process, run once per mode."""
    done = {}

    def run(mode):
        if mode not in done:
            home = tmp_path_factory.mktemp(mode)
            result = subprocess.run(
                [sys.executable, __file__, mode], capture_output=True, text=True, timeout=150, check=False,
                env=dict(os.environ, HERMES_HOME=str(home), PATH=f'{home}{os.pathsep}{os.environ["PATH"]}'))
            assert result.returncode == 0, result.stdout + result.stderr
            done[mode] = json.loads((home / 'outcomes.json').read_text())
        return done[mode]
    return run


@pytest.mark.platforms('posix')
@pytest.mark.parametrize('mode, scenario, comments', [
    ('agent', 'markdown-401', [f'Findings:\n- First\n- Second\n\n{NEUTRAL}']),
    ('agent', 'dropped-401', [KEPT]),
    ('agent', 'dropped-402', [KEPT]),
    ('agent', 'dropped-invalid', [KEPT]),
    ('agent', 'closed-401', [KEPT]),
    ('agent', 'stalled-tool-401', [KEPT]),
    ('agent', 'window-full', [KEPT]),
    ('agent', 'recovered', [REVIEW]),
    ('agent', 'quoting-401', [f'{QUOTING}\n\n{NEUTRAL}']),
    ('agent', 'plain-401', [NEUTRAL]),
    ('agent', 'answered', [REVIEW]),
    ('proxy', 'single-review', [KEPT]),
    ('proxy', 'no-answer', [NEUTRAL]),
    ('proxy', 'partial-answer', [REVIEW]),
    ('proxy', 'window-full', [KEPT]),
    ('proxy', 'streamed-error', [KEPT]),
    ('proxy', 'streamed-cancelled', [KEPT]),
    ('proxy', 'bare-error', [KEPT]),
    ('proxy', 'closed-early', [KEPT]),
    ('proxy', 'error-as-content', [NEUTRAL]),
    ('proxy', 'hermes-failure-copy', [NEUTRAL]),
    ('proxy', 'answered', [REVIEW]),
])
def test_a_failed_run_posts_the_review_it_has_and_never_the_error(posted, mode, scenario, comments):
    assert posted(mode)[scenario]['comments'] == comments


@pytest.mark.platforms('posix')
def test_a_run_that_spent_its_turn_limit_without_a_word_posts_the_neutral_line(posted):
    assert posted('budget')['empty']['comments'] == [NEUTRAL]


@pytest.mark.platforms('posix')
@pytest.mark.parametrize('mode', ['agent', 'budget'])
def test_a_run_stopped_for_repeating_a_failing_tool_posts_the_neutral_line(posted, mode):
    """The stop notice is Hermes's text on a turn that is not marked failed."""
    assert posted(mode)['guardrail']['comments'] == [NEUTRAL]
    private = posted(mode)['log:guardrail']
    assert private['comments'] == [] and 'I stopped retrying' in private['reply'] and NEUTRAL not in private['reply']


@pytest.mark.platforms('posix')
def test_what_a_turn_stores_does_not_depend_on_the_public_comment_rule(posted):
    """The API reports the stored ``partial`` flag, so the presenter's own marks must not move it."""
    assert posted('budget')['log:guardrail']['partial'] is True
    assert posted('agent')['log:guardrail']['partial'] is False


@pytest.mark.platforms('posix')
def test_a_follow_on_turn_with_a_rejected_key_posts_only_the_neutral_line(posted):
    """A finished background job starts a turn on the same PR, without a new webhook delivery."""
    turn = posted('agent')['follow-on-401']
    assert turn['calls'] >= 1 and turn['comments'] == [NEUTRAL]


@pytest.mark.platforms('posix')
def test_a_follow_on_turn_over_the_session_limit_posts_no_limit_notice(posted):
    assert posted('limit')['follow-on']['comments'] == [NEUTRAL]


@pytest.mark.platforms('posix')
@pytest.mark.parametrize('scenario', ['streamed-error', 'bare-error', 'error-as-content', 'hermes-failure-copy'])
def test_a_proxy_stream_that_ends_in_an_error_logs_the_cause(posted, scenario):
    assert LEAK in posted('proxy')[scenario]['log']


@pytest.mark.platforms('posix')
@pytest.mark.parametrize('mode, scenario', [('agent', 'closed-401'), ('proxy', 'error-as-content')])
def test_a_route_that_is_not_a_public_comment_still_gets_the_error(posted, mode, scenario):
    """The operator's own ``log`` route: the review and the provider's words, no neutral line."""
    private = posted(mode)[f'log:{scenario}']
    assert private['comments'] == [] and LEAK in private['reply'] and NEUTRAL not in private['reply']
    assert (REVIEW in private['reply']) is (mode == 'agent')


# ---- the gateway process the tests above read ---------------------------------------------------

def _chunk(delta, finish=None, **extra):
    return {'id': 'c', 'object': 'chat.completion.chunk', 'created': 1, 'model': 'stub-model',
            'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}], **extra}


_ERROR = {'error': {'message': LEAK, 'type': 'agent_error'}}
_HERMES = {'hermes': {'completed': False, 'partial': False, 'failed': True, 'error': LEAK}}
_WORDS = [_chunk({'content': FIRST}), _chunk({'content': SECOND})]
_PROXY_STREAMS = {  # scenario -> (frames, whether the stream ends with [DONE])
    'streamed-error': ([*_WORDS, _chunk({}, 'error', **_ERROR, **_HERMES)], True),
    'streamed-cancelled': ([*_WORDS, _chunk({}, 'cancelled', **_HERMES)], True),
    'bare-error': ([*_WORDS, _ERROR], True),
    'closed-early': (_WORDS, False),
    'error-as-content': ([_chunk({'content': LEAK}), _chunk({}, 'error', **_ERROR)], True),
    # A remote Hermes that failed before it streamed anything sends its failure copy as one content frame.
    'hermes-failure-copy': ([_chunk({'content': COPY.replace(LEAK, 'see the log')}),
                             _chunk({}, 'error', **_ERROR, **_HERMES)], True),
    'answered': ([*_WORDS, _chunk({}, 'stop')], True),
}


async def _probe(mode, home):
    from unittest.mock import AsyncMock

    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer

    scenario, calls, gate = '', 0, asyncio.Event()

    async def complete(request):
        nonlocal calls
        body = await request.json()
        calls += 1
        if mode == 'limit':
            if 'HOLD' in json.dumps(body['messages']):
                await gate.wait()
            frames, done = [*_WORDS, _chunk({}, 'stop')], True
        elif mode == 'proxy' and scenario in ('single-review', 'no-answer', 'partial-answer', 'window-full'):
            from agent.turn_truncation import _CEILING_NO_TEXT, _WINDOW_FILLED, partial_result
            from gateway.platforms.api_server import APIServerAdapter, ThreadSafeAsyncQueue
            remote = APIServerAdapter(PlatformConfig(enabled=True, token='loopback-only'))
            queue = ThreadSafeAsyncQueue()
            if scenario == 'single-review':
                queue.put_nowait(REVIEW)
                outcome_result = _HERMES['hermes']
            elif scenario == 'window-full':
                notice = _WINDOW_FILLED.format(prompt=199990, ctx=200000)
                outcome_result = partial_result([], 1, f'{REVIEW}\n\n{notice}',
                                                'Prompt used 199990 of 200000 context tokens; no room to answer',
                                                answer_kept=True)
                outcome_result['answer_text'] = REVIEW
            else:
                kept = scenario == 'partial-answer'
                outcome_result = partial_result([], 4, REVIEW if kept else _CEILING_NO_TEXT,
                                                'Response remained truncated after 4 continuation attempts', answer_kept=kept)
            queue.put_nowait(None)
            result = asyncio.get_running_loop().create_future()
            result.set_result((outcome_result, {}))
            return await remote._write_sse_chat_completion(request, 'c', 'stub-model', 1, queue, result)
        elif mode == 'proxy':
            frames, done = _PROXY_STREAMS[scenario]
        elif scenario == 'guardrail':
            call = {'index': 0, 'id': f'call_{calls}', 'type': 'function', 'function': {
                'name': 'read_file', 'arguments': json.dumps({'path': f'/nonexistent/{calls}'})}}
            frames, done = [_chunk({'tool_calls': [call]}), _chunk({}, 'tool_calls')], True
        elif scenario == 'empty':
            frames, done = [_chunk({'content': ''}), _chunk({}, 'stop')], True
        elif scenario == 'answered' or (scenario == 'recovered' and calls > 1):
            frames, done = [*_WORDS, _chunk({}, 'stop')], True
        elif scenario == 'window-full':
            full = {'prompt_tokens': 199_990, 'completion_tokens': 10, 'total_tokens': 200_000}
            frames, done = [*_WORDS, _chunk({}, 'length', usage=full)], True
        elif calls > 1 or scenario == 'plain-401':
            if scenario == 'dropped-invalid':
                return web.json_response({'id': 'c', 'object': 'chat.completion', 'model': 'stub-model', 'created': 1,
                                          'choices': [], 'error': {'code': 502, 'message': LEAK}})
            return web.json_response({'error': {'message': LEAK, 'type': 'invalid_request_error'}},
                                     status=402 if scenario == 'dropped-402' else 401)
        else:  # the stream dies after some of the review
            frames, done = ([_chunk({'content': QUOTING})] if scenario == 'quoting-401' else _WORDS), False
            if scenario == 'markdown-401':
                frames = [_chunk({'content': part}) for part in ('Findings:', '\n', '- First', '\n- Second')]
            if scenario == 'stalled-tool-401':
                frames = [*_WORDS, _chunk({'tool_calls': [{'index': 0, 'id': 't', 'type': 'function', 'function': {
                    'name': 'read_file', 'arguments': '{"pa'}}]})]
        response = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await response.prepare(request)
        for frame in frames:
            await response.write(f'data: {json.dumps(frame)}\n\n'.encode())
        if done:
            await response.write(b'data: [DONE]\n\n')
        elif mode != 'proxy' and scenario != 'closed-401':  # that one ends cleanly, without a finish reason
            request.transport.close()  # what was written still arrives, then the connection is gone
        return response

    async def models(_request):
        return web.json_response({'object': 'list', 'data': [
            {'id': 'stub-model', 'object': 'model', 'context_length': 200000}]})

    app = web.Application()
    app.router.add_post('/v1/chat/completions', complete)
    app.router.add_get('/v1/models', models)
    async with TestServer(app) as server:
        url = str(server.make_url('')).rstrip('/')
        os.environ.update(OPENAI_API_KEY='loopback-only', OPENAI_BASE_URL=f'{url}/v1')
        if mode == 'proxy':
            os.environ['GATEWAY_PROXY_URL'] = url
        (home / 'config.yaml').write_text(json.dumps({
            'model': {'default': 'stub-model', 'provider': 'custom', 'base_url': f'{url}/v1', 'context_length': 200000},
            'agent': {'max_turns': 1 if mode == 'budget' else 20, 'api_max_retries': 1},
            'auxiliary': {'title_generation': {'enabled': False}},
            'platform_toolsets': {'webhook': ['file']},
            'tool_loop_guardrails': {'hard_stop_after': {'same_tool_failure': 1 if mode == 'budget' else 2}},
            **({'max_concurrent_sessions': 1} if mode == 'limit' else {})}))

        from gateway.config import Platform, PlatformConfig
        from gateway.platforms.webhook import WebhookAdapter
        from gateway.run import GatewayRunner
        from gateway.session_authority import initialize_session_authority
        from gateway.session_results import prepare_result
        from tests.waiting import async_wait_until

        runner = GatewayRunner()
        runner.config.multiplex_profiles = False
        await initialize_session_authority(runner, profile_id='default', instance_id='public-comment')
        extra = {'repo': 'acme/widgets', 'pr_number': '7'}
        adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
            'host': '127.0.0.1', 'port': 0, 'secret': 'hook-secret',
            'routes': {name: {'prompt': '{text}', 'deliver': name, 'deliver_extra': extra}
                       for name in ('github_comment', 'log')}}))
        adapter.gateway_runner = runner
        runner.adapters[Platform.WEBHOOK] = adapter
        runner._wire_adapter_handlers(adapter)
        run_agent, results = runner._run_agent, []

        async def run_and_keep(*args, **kwargs):
            results.append(await run_agent(*args, **kwargs))
            return results[-1]
        runner._run_agent = run_and_keep
        send = adapter.send = AsyncMock(side_effect=adapter.send)
        assert await adapter.connect()
        port = next(iter(adapter._runner.sites))._server.sockets[0].getsockname()[1]
        comments, log = home / 'comments', home / 'gateway.log'

        async def deliver(client, route, text):
            body = json.dumps({'text': text}).encode()
            answer = await client.post(f'http://127.0.0.1:{port}/webhooks/{route}', data=body, headers={
                'X-GitHub-Event': 'push',
                'X-Hub-Signature-256': 'sha256=' + hmac.new(b'hook-secret', body, hashlib.sha256).hexdigest()})
            assert answer.status == 202, await answer.text()

        async def settled():
            await async_wait_until(lambda: not adapter._background_tasks and not runner._running_agent_count(),
                                   timeout=60, what='the webhook run to settle')

        def outcome(since):
            row, value = {'payload': {'text': ''}}, dict(results[-1])
            return {'partial': bool(prepare_result(row, '', 'completed', {'result': value, 'usage': {}})[1]['result'].get('partial')),
                    'comments': [json.loads(line) for line in comments.read_text().splitlines()[since[0]:]],
                    'log': log.read_text()[since[1]:],
                    'reply': '\n'.join(str(call.args[1] if len(call.args) > 1 else call.kwargs.get('content'))
                                       for call in send.await_args_list[since[2]:])}

        def mark():
            return len(comments.read_text().splitlines()), len(log.read_text()), send.await_count

        async def follow_on(entry, since):
            assert await runner._inject_watch_notification('Background job finished', {
                'session_key': entry.session_key, 'platform': 'webhook', 'chat_type': 'webhook',
                'chat_id': entry.origin.chat_id, 'session_id': 'p1', 'type': 'completion', 'exit_code': 0,
                'parent_session_id': entry.session_id, 'started_at': 1.0, 'output': 'done'})
            await async_wait_until(lambda: mark()[0] > since[0], timeout=30, what='the follow-on turn to answer')

        outcomes = {}
        async with ClientSession() as client:
            if mode == 'limit':
                await deliver(client, 'github_comment', 'first review')
                await settled()
                entry = list(runner.session_store._entries.values())[-1]
                await deliver(client, 'github_comment', 'HOLD this one')
                await async_wait_until(lambda: calls == 2, timeout=30, what='the second run to reach the model')
                since = mark()
                await follow_on(entry, since)
                outcomes['follow-on'] = outcome(since)
                gate.set()
                await settled()
            else:
                names = {'proxy': ['single-review', 'no-answer', 'partial-answer', 'window-full', *_PROXY_STREAMS, 'log:error-as-content'], 'budget': ['empty', 'guardrail', 'log:guardrail'], 'agent': [
                    'markdown-401', 'dropped-401', 'dropped-402', 'dropped-invalid', 'closed-401', 'stalled-tool-401', 'window-full', 'quoting-401',
                    'plain-401', 'answered', 'recovered', 'guardrail', 'log:closed-401', 'log:guardrail']}[mode]
                for name in names:
                    route, _, scenario = name.rpartition(':')
                    calls, since = 0, mark()
                    await deliver(client, route or 'github_comment', f'review {name}')
                    await settled()
                    outcomes[name] = outcome(since)
                if mode == 'agent':
                    scenario, calls = 'answered', 0
                    await deliver(client, 'github_comment', 'review that starts a background job')
                    await settled()
                    entry = max(runner.session_store._entries.values(), key=lambda kept: kept.updated_at)
                    scenario, calls, since = 'plain-401', 0, mark()
                    await follow_on(entry, since)
                    await settled()
                    outcomes['follow-on-401'] = {**outcome(since), 'calls': calls}
        (home / 'outcomes.json').write_text(json.dumps(outcomes))
        await adapter.disconnect()


def _main():
    import logging
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    home = Path(os.environ['HERMES_HOME'])
    (home / 'comments').touch()
    (home / 'gh').write_text(
        f'#!{sys.executable} -I\nimport json, sys\nbody = sys.argv[sys.argv.index("--body") + 1]\n'
        f'with open({str(home / "comments")!r}, "a") as out:\n    print(json.dumps(body), file=out)\n')
    (home / 'gh').chmod(0o755)
    logging.basicConfig(level=logging.INFO, filename=home / 'gateway.log')
    asyncio.run(_probe(sys.argv[1], home))


if __name__ == '__main__':
    import traceback
    status = 0
    try:
        _main()
    except BaseException:
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
