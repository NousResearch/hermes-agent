"""Model-facing file pointers from host-side tool output producers."""

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from terminal_backends.environment_output import _finalize_wait_result, _new_output_collector
from tools.builtin.files.tool import read_file_tool
from tools.mcp import handlers, manager
from tools.terminal_tool_result import finalize_foreground_result


@pytest.fixture(params=['session', 'local', 'persistent', 'ssh'])
def backend(request, tmp_path, monkeypatch):
    mode = request.param
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setenv('TERMINAL_ENV', mode if mode in ('local', 'ssh') else 'docker')
    monkeypatch.setenv('TERMINAL_CONTAINER_PERSISTENT', str(mode == 'persistent'))
    return mode


@pytest.mark.parametrize('flow', ['embedded', 'utility'])
def test_binary_resource(backend, tmp_path, monkeypatch, flow):
    data = b'%PDF-1.4 example'
    block = SimpleNamespace(uri='file:///report.pdf', mimeType='application/pdf', blob=base64.b64encode(data).decode())
    if flow == 'embedded':
        result = SimpleNamespace(content=[SimpleNamespace(type='resource', resource=block)],
                                 isError=False, structuredContent=None)
        text = handlers._render_call_tool_result(result, 'demo', for_model=True)
    else:
        session = SimpleNamespace(read_resource=AsyncMock(return_value=SimpleNamespace(contents=[block])))
        server = SimpleNamespace(session=session, _rpc_lock=asyncio.Lock())
        monkeypatch.setattr(manager, '_get_connected_server_for_call', lambda name: server)
        monkeypatch.setattr(handlers, '_dispatch', lambda name, sv, op, call, *a, **kw: asyncio.run(call()))
        monkeypatch.setattr(handlers, '_check_call_admission', lambda *a: None)
        text = handlers._make_read_resource_handler('demo', 10)({'uri': block.uri})
    text = json.loads(text)['result']
    path, = tmp_path.rglob('*report.pdf')
    assert path.read_bytes() == data and 'application/pdf' in text
    if backend == 'session':
        assert 'unavailable in this sandbox' in text and 'read_file' not in text and path.name not in text
    else:
        assert f'MCP resource saved to {path}' in text and 'read_file or terminal tools' in text


def test_foreground_overflow(backend, tmp_path, monkeypatch):
    monkeypatch.setattr('tools.results.get_max_bytes', lambda: 4096)
    collector = _new_output_collector(object(), True)
    output = 'start\n' + 'abcdefg\n' * 20000 + 'end\n'
    collector.append(output)
    result = _finalize_wait_result(collector, collector.render(), 0)
    obj = json.loads(finalize_foreground_result(
        command='show', result=result, env=SimpleNamespace(),
        env_type=backend if backend in ('local', 'ssh') else 'docker', effective_task_id='session',
        task_id='session', session_id='session', session_key='k', workdir=None, command_cwd=None, approval_note=None))
    assert 'start' in obj['output'] and 'end' in obj['output'] and obj['output_total_chars'] == len(output)
    stored, = (tmp_path / 'cache' / 'artifacts' / 'terminal-output').glob('*.txt')
    assert stored.read_text() == output
    assert 'full_output_path' not in obj and str(stored) not in str(obj)
    artifact = obj['output_artifact']
    assert artifact['uri'].startswith('hermes-artifact://terminal-output/')
    assert artifact['uri'] in obj['truncation_note'] and 'read_file' in obj['truncation_note']
    page = json.loads(read_file_tool(artifact['uri'], offset=1, limit=2, task_id='session'))
    assert page['content'] == '1|start\n2|abcdefg' and page['artifact_ref'] == artifact['uri']


def test_manual_job_completion(backend, monkeypatch):
    from cron.jobs import get_cron_output_dir
    from tools import cronjob_tools

    path = get_cron_output_dir() / 'demo' / 'report.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('report content' * 300)
    monkeypatch.setattr(cronjob_tools, 'get_job', lambda job_id: {})
    result = cronjob_tools._manual_run_completion({'success': True}, 'demo', 'Report', 'local', 0)
    summary = result['summary']
    assert 'report content' in summary and 'truncated' in summary
    if backend == 'session':
        assert path.name not in summary and 'unavailable in this sandbox' in summary
    else:
        assert f'full output: {path}' in summary
