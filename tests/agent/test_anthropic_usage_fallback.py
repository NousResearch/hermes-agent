import json
import time

import httpx
import pytest

from agent import account_usage


@pytest.mark.parametrize('explicit', [False, True])
def test_usage_403_retries_pool_only_for_account_display(tmp_path, monkeypatch, explicit):
    home = tmp_path / 'hermes'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('ANTHROPIC_TOKEN', 'sk-ant-oat01-inference')
    (home / 'auth.json').write_text(json.dumps({'credential_pool': {'anthropic': [{
        'id': 'usage', 'source': 'manual:hermes_pkce', 'auth_type': 'oauth',
        'access_token': 'sk-ant-oat01-usage', 'expires_at': int(time.time() * 1000) + 3600000,
        'priority': 0,
    }]}}), encoding='utf-8')
    seen = []

    def get(url, headers, *, timeout):
        seen.append(headers['Authorization'])
        if headers['Authorization'].endswith('-inference'):
            httpx.Response(403, request=httpx.Request('GET', url)).raise_for_status()
        return {'seven_day': {'utilization': 49}}

    monkeypatch.setattr(account_usage, '_get_json', get)
    if explicit:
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
        snapshot = account_usage.fetch_account_usage('anthropic')
        assert snapshot is not None
        assert snapshot.windows[0].used_percent == 49
    assert seen == ['Bearer sk-ant-oat01-inference', 'Bearer sk-ant-oat01-usage']
