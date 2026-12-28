"""Offline contracts for the optional system Metal service."""

import json
import plistlib
from unittest.mock import MagicMock

import pytest


def test_discovery_requires_token_and_pins_the_endpoint(monkeypatch):
    from scripts import shared_metal as metal

    connection = MagicMock()
    monkeypatch.setattr(metal.http.client, 'HTTPSConnection', connection)
    monkeypatch.delenv(metal.KEY_ENV, raising=False)
    with pytest.raises(ValueError):
        metal.discover()
    connection.assert_not_called()
    token = 'x' * 40
    monkeypatch.setenv(metal.KEY_ENV, token)
    response = connection.return_value.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"data":[{"id":"off","base_url":"https://example.invalid"}]}'
    aliases = metal.discover()
    assert aliases == {'metal-off': metal.client_alias('off')}
    assert token not in json.dumps(aliases)
    assert connection.call_args.args == ('127.0.0.1', 18080)
    context = connection.call_args.kwargs['context']
    assert context.check_hostname and context.verify_mode == metal.ssl.CERT_REQUIRED
    connection.return_value.request.assert_called_once_with(
        'GET', '/v1/models', headers={'Authorization': f'Bearer {token}'})
    response.status = 302
    with pytest.raises(ValueError, match='302'):
        metal.discover()
    assert connection.return_value.request.call_count == 2
    assert connection.return_value.close.call_count == 2


def test_router_mode_and_enrollment():
    from scripts.shared_metal import make_job, client_alias

    job = make_job(64, 12, 2, 16, 300, router=True)
    args = job['ProgramArguments']
    assert '--models-preset' in args and '--model' not in args
    assert args[args.index('--models-max') + 1] == '1'
    assert args[args.index('--models-memory-margin') + 1] == '16384'
    assert '--api-key-file' in args and job['RunAtLoad'] and job['KeepAlive']
    alias = client_alias('example-8b')
    assert alias['base_url'] == 'https://127.0.0.1:18080/v1'
    assert alias['key_env'] and 'api_key' not in alias
    with pytest.raises(ValueError):
        client_alias('bad\nname')


def test_launchd_limits_and_isolation():
    from scripts.shared_metal import make_job

    job = plistlib.loads(plistlib.dumps(make_job(64, 12, 2, 16, 300)))
    assert job["UserName"] == "_hermesmetal"
    args = job["ProgramArguments"]
    assert args[0].startswith("/private/var/db/")
    assert args.count("--model") == 1 and "--models-dir" not in args
    for flag, value in {
        "--host": "127.0.0.1", "--parallel": "2", "--ctx-size": "131072",
        "--fit-target": "16384", "--sleep-idle-seconds": "300",
    }.items():
        assert args[args.index(flag) + 1] == value
    assert {"--ssl-key-file", "--ssl-cert-file", "--no-ui", "--no-slots",
            "--log-disable", "--offline"} <= set(args)
    assert "--api-key" not in args


@pytest.mark.parametrize("params", [
    (32, 12, 2, 8, 300), (64, 12, 0, 8, 300), (64, 12, 1, 0, 300),
    (64, 12, 1, 8, 0), (64, 0, 1, 8, 300),
])
def test_refuse_unsafe_limits(params):
    from scripts.shared_metal import make_job

    with pytest.raises(ValueError):
        make_job(*params)
