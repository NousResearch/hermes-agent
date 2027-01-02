import json
import os
import time

import httpx
import pytest

from agent import account_usage, account_usage_cache


@pytest.mark.parametrize('mode', ['display', 'explicit', 'json', 'limited'])
def test_usage_403_retries_pool_only_for_account_display(tmp_path, monkeypatch, mode, capsys):
    from argparse import Namespace

    from hermes_cli.subcommands.usage import cmd_usage

    home = tmp_path / 'hermes'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('ANTHROPIC_TOKEN', 'sk-ant-oat01-inference')
    # The profile now previews the pool before considering the environment.
    (home / 'config.yaml').write_text('credential_pool_strategies:\n  anthropic: fill_first\n')
    (home / 'auth.json').write_text(json.dumps({'credential_pool': {'anthropic': [{
        'id': 'primary', 'source': 'manual:hermes_pkce', 'auth_type': 'oauth',
        'access_token': os.environ['ANTHROPIC_TOKEN'], 'expires_at': int(time.time() * 1000) + 3600000,
        'priority': 0,
    }, {
        'id': 'usage', 'source': 'manual:hermes_pkce', 'auth_type': 'oauth',
        'access_token': 'sk-ant-oat01-usage', 'expires_at': int(time.time() * 1000) + 3600000,
        'priority': 1,
    }]}}), encoding='utf-8')
    seen = []

    def get(url, headers, *, timeout):
        seen.append(headers['Authorization'])
        if headers['Authorization'].endswith('-inference'):
            httpx.Response(403, request=httpx.Request('GET', url)).raise_for_status()
        if mode == 'limited':
            httpx.Response(429, request=httpx.Request('GET', url)).raise_for_status()
        return {'seven_day': {'utilization': 49}}

    monkeypatch.setattr(account_usage, '_get_json', get)
    assert account_usage.resolve_anthropic_token() == os.environ['ANTHROPIC_TOKEN']
    assert account_usage.fetch_account_usage('anthropic', _attempt=account_usage._UsageAttempt(automatic=True)) is None
    assert seen == ['Bearer ' + os.environ['ANTHROPIC_TOKEN']]
    seen.clear()
    if mode == 'explicit':
        assert account_usage.fetch_account_usage(
            'anthropic', api_key='sk-ant-oat01-inference', read_only=True, identity_id='inference',
        ) is None
        assert seen == ['Bearer sk-ant-oat01-inference']
        seen.clear()
        assert not account_usage.account_limit_lines('anthropic', api_key='sk-ant-oat01-other-inference')
        assert seen == ['Bearer sk-ant-oat01-other-inference']
        seen.clear()
        lines = account_usage.account_limit_lines(
            'anthropic', base_url='https://api.anthropic.com', api_key='sk-ant-oat01-inference',
        )
        assert any('49%' in line for line in lines)
        assert any('different OAuth login' in line for line in lines)
    else:
        code = cmd_usage(Namespace(provider='anthropic', json=mode == 'json'))
        out, err = capsys.readouterr()
        if mode == 'json':
            assert code == 1 and not out and '403' in err
            assert seen == ['Bearer ' + os.environ['ANTHROPIC_TOKEN']]
            return
        assert code == 0 and 'different OAuth login' in out
        assert ('Rate limited' if mode == 'limited' else '49%') in out
    assert account_usage_cache.cached_account_usage('anthropic') is None
    assert seen == ['Bearer sk-ant-oat01-inference', 'Bearer sk-ant-oat01-usage']
