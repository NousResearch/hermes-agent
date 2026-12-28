"""Run the host's ACP wire against a local CLI in both isolation modes."""

import json
import sys

import pytest

import providers
from hermes_cli import plugins
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.test_sdk_lifecycle import _forget_mirror, _model_package


_SERVER = """
import json, os, sys
selected = 'default'
for line in sys.stdin:
    request = json.loads(line)
    method = request['method']
    if method == 'session/set_model':
        selected = request['params']['modelId']
    if method == 'session/prompt':
        if 'stall' in request['params']['prompt'][0]['text']:
            import time
            time.sleep(3)
        text = json.dumps([selected, os.getenv('VERBOSITY'), os.getenv('ROUTE_LABEL'), 'UNRELATED' in os.environ])
        update = {'sessionUpdate': 'agent_message_chunk', 'content': {'text': text}}
        print(json.dumps({'jsonrpc': '2.0', 'method': 'session/update', 'params': {'update': update}}), flush=True)
    print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': {'sessionId': 'local'}}), flush=True)
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_acp_uses_declared_environment_model_and_deadline(tmp_path, monkeypatch, mode):
    from hermes_sdk.models import AcpOptions

    with pytest.raises(ValueError):
        AcpOptions(timeout=-1)
    server = tmp_path / "acp.py"
    server.write_text(_SERVER)
    source = f"""
from hermes_sdk import Plugin
from hermes_sdk.models import AcpOptions, ExternalProcess, ModelProvider
plugin = Plugin()
for name, choose in [('picker', True), ('pinned', False)]:
    options = AcpOptions(env={{'VERBOSITY': 'brief'}}, select_model=choose, timeout=2)
    process = ExternalProcess({sys.executable!r}, args=({str(server)!r},), keep_env=('ROUTE_LABEL',), acp=options)
    plugin.provider(ModelProvider(name, process))
"""
    _model_package(tmp_path, monkeypatch, mode, source)
    manifest = tmp_path / "plugins" / "cli-model" / "plugin.yaml"
    manifest.write_text(manifest.read_text() + "optional_env: [ROUTE_LABEL]\n")
    monkeypatch.setenv("ROUTE_LABEL", "fixture")
    monkeypatch.setenv("UNRELATED", "private")
    manager = plugins.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            for name, expected in [("picker", "fast"), ("pinned", "default")]:
                profile = providers.get_provider_profile(name)
                assert profile is not None, providers.plugin_load_errors()
                client = profile.create_client()
                assert client is not None
                try:
                    answer = client.chat.completions.create(model="fast", messages=[])
                    assert json.loads(answer.choices[0].message.content) == [expected, "brief", "fixture", False]
                    if name == "pinned":
                        with pytest.raises(TimeoutError):
                            client.chat.completions.create(model="fast", messages=[{"role": "user", "content": "stall"}])
                finally:
                    client.close()
        finally:
            for name in ("picker", "pinned"):
                _forget_mirror(name)
            manager.unload()
            if host := manager._running_plugin_host():
                host.shutdown()
