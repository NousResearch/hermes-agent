import argparse
import asyncio
import json

import pytest

from hermes_cli._parser import build_top_level_parser
from hermes_cli.execution_gate import execute_direct, select_execution_mode
from hermes_cli.gateway_client import GatewayClientError


def args(*flags):
    return build_top_level_parser()[0].parse_args(list(flags))


def test_default_and_literal_auto():
    assert select_execution_mode(args('-z', 'Reply exactly OK')) == 'agent'
    assert select_execution_mode(args('--execution-mode', 'auto', '-z', 'Reply exactly OK')) == 'direct'
    assert select_execution_mode(args('--execution-mode', 'auto', '-z', 'Reply with the result of ls')) == 'agent'
    assert select_execution_mode(args('--execution-mode', 'auto', '-z', 'Reply exactly OK', '--toolsets', 'file')) == 'agent'


def test_direct_refuses_context_and_bounded_requires_tools():
    with pytest.raises(GatewayClientError):
        select_execution_mode(args('--execution-mode', 'direct', '-z', 'OK', '--resume', 'old'))
    with pytest.raises(GatewayClientError):
        select_execution_mode(args('--execution-mode', 'bounded', '-z', 'OK'))
    assert select_execution_mode(args('--execution-mode', 'bounded', '-z', 'OK', '--toolsets', 'file')) == 'bounded'


@pytest.mark.parametrize('status,calls,expected', [('unsupported', 0, None), ('unsupported', 1, 2), ('failed', 1, 2)])
def test_auto_falls_back_only_before_inference(status, calls, expected):
    class Client:
        async def rpc(self, *a, **kw):
            return {'text': '', 'direct_receipt': {'status': status, 'api_calls': calls}}
    opts = argparse.Namespace(execution_mode='auto', usage_file=None)
    assert asyncio.run(execute_direct(Client(), {'session_id': 's'}, opts, 'OK')) == expected


def test_receipt_and_unknown_outcome(tmp_path, capsys):
    class Client:
        async def rpc(self, name, **kw):
            assert name == 'llm.oneshot' and kw['direct'] is True
            return {'text': 'OK', 'direct_receipt': {'status': 'completed', 'api_calls': 1,
                    'total_tokens': 3, 'cost_status': 'unknown'}}
    path = tmp_path / 'usage.json'
    opts = argparse.Namespace(execution_mode='direct', usage_file=str(path))
    assert asyncio.run(execute_direct(Client(), {'session_id': 's'}, opts, 'OK')) == 0
    assert capsys.readouterr().out == 'OK\n'
    report = json.loads(path.read_text())
    assert report['api_calls'] == 1 and report['total_tokens'] == 3
    assert report['execution_mode'] == 'direct' and report['cost_status'] == 'unknown'

    class Lost:
        async def rpc(self, *a, **kw):
            raise TimeoutError()
    assert asyncio.run(execute_direct(Lost(), {'session_id': 's'}, opts, 'OK')) == 2
    report = json.loads(path.read_text())
    assert report['failed'] and report['api_calls'] is None


@pytest.mark.parametrize('prompt', [
    'Classify "great service" as one of [positive, negative]. Return only the label.',
    'Extract the email address from "Contact a@example.com". Return only the value.',
])
def test_auto_closed_inline_tasks(prompt):
    assert select_execution_mode(args('--execution-mode', 'auto', '-z', prompt)) == 'direct'
    assert select_execution_mode(args('--execution-mode', 'auto', '-z', prompt, '--toolsets', 'file')) == 'agent'
    assert select_execution_mode(args('--execution-mode', 'auto', '-z', prompt + ' Read a file.')) == 'agent'


@pytest.mark.parametrize('mode,limit', [('auto', '128'), ('agent', '128'), ('direct', '0'), ('direct', '513')])
def test_direct_token_cap_requires_explicit_bounded_mode(mode, limit):
    with pytest.raises(GatewayClientError):
        select_execution_mode(args('--execution-mode', mode, '--direct-max-tokens', limit, '-z', 'OK'))


def test_direct_limit_is_forwarded():
    class Client:
        async def rpc(self, *a, **kw):
            assert kw['max_tokens'] == 256
            return {'text': 'OK', 'direct_receipt': {'status': 'completed', 'api_calls': 1}}
    opts = args('--execution-mode', 'direct', '--direct-max-tokens', '256', '-z', 'OK')
    assert select_execution_mode(opts) == 'direct'
    assert asyncio.run(execute_direct(Client(), {'session_id': 's'}, opts, 'OK')) == 0
