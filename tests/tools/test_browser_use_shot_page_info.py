"""Exercise page_info through browser_exec and the installed harness, with a JS-backed CDP stub."""
import json
import shutil
import textwrap

import pytest

from tests.tools import test_browser_use_shot as screenshots
from tests.tools.test_browser_use_shot import run_exec  # shared real harness fixture


_PAGE_TRANSPORT = screenshots._FAKE_TRANSPORT + textwrap.dedent(r'''
    import subprocess, shutil

    def cdp(method, session_id=None, _response_timeout=5.0, **params):
        log({"method": method})
        assert method == "Runtime.evaluate", method
        script = """
            const vm = require('node:vm');
            const mode = process.argv[1];
            const document = {title: 'Test', readyState: mode === 'empty' ? 'loading' : 'complete',
                documentElement: mode === 'empty' ? null : {scrollWidth: 3000, scrollHeight: 5000}};
            const context = {document, location: {href: 'https://example.test/'},
                innerWidth: 1280, innerHeight: 720, scrollX: 2, scrollY: 3};
            if (mode === 'error') delete context.location;
            try { console.log(JSON.stringify({result: {value: vm.runInNewContext(process.argv[2], context)}})); }
            catch (e) { console.log(JSON.stringify({exceptionDetails: {text: String(e)}})); }
        """
        result = subprocess.run([shutil.which('node'), '-e', script, os.environ['PAGE_MODE'], params['expression']],
                                capture_output=True, text=True, check=True, timeout=10)
        return json.loads(result.stdout)

    h.cdp = cdp
    h._send = lambda req: {"dialog": {"type": "alert", "message": "hello"}} if os.environ['PAGE_MODE'] == 'dialog' else {}
    if os.environ['PAGE_MODE'] == 'custom':
        h.page_info = lambda: {"custom": True}
''')


@pytest.fixture
def page_exec(monkeypatch, request):
    monkeypatch.setattr(screenshots, '_FAKE_TRANSPORT', _PAGE_TRANSPORT)
    return request.getfixturevalue('run_exec')


@pytest.mark.skipif(shutil.which('node') is None, reason='node is needed to execute the page expression')
@pytest.mark.parametrize('mode', ['empty', 'loaded', 'dialog', 'custom', 'error'])
def test_page_info_reports_document_state_and_preserves_other_paths(page_exec, monkeypatch, mode):
    monkeypatch.setenv('PAGE_MODE', mode)
    result, _shot, calls = page_exec(True, code='import json\nprint("PAGE_INFO", json.dumps(page_info()))')
    if mode == 'error':
        assert result.get('success') is False
        assert 'ReferenceError: location is not defined' in json.dumps(result)
        return
    assert result.get('success') is True, result
    output = result.get('output', '') + result.get('stdout', '')
    line = next(line for line in output.splitlines() if line.startswith('PAGE_INFO '))
    value = json.loads(line.removeprefix('PAGE_INFO '))
    if mode in ('dialog', 'custom'):
        assert value == ({'dialog': {'type': 'alert', 'message': 'hello'}} if mode == 'dialog' else {'custom': True})
        assert not calls  # a blocked JS thread must never be evaluated
    else:
        assert value == {'url': 'https://example.test/', 'title': 'Test', 'w': 1280, 'h': 720, 'sx': 2, 'sy': 3,
                         'pw': None if mode == 'empty' else 3000, 'ph': None if mode == 'empty' else 5000,
                         'readyState': 'loading' if mode == 'empty' else 'complete'}
        assert calls == [{'method': 'Runtime.evaluate'}]
