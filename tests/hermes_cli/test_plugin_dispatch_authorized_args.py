"""Plugin dispatch policy regressions for #138864, #138933 and #156359."""
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from hermes_cli import plugins
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tools.registry import registry

class AuthorizedPluginArgumentsTests(unittest.TestCase):

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='policy-', dir=os.environ['TMPDIR'])
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name) / 'home'
        self.home.mkdir()
        (self.home / 'config.yaml').write_text('plugins:\n  entries:\n    policy-fixture:\n      mcp_allowlist: [fixture]\n')
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {'HERMES_HOME': str(self.home), 'HOME': str(self.home)}))
        self.manager = PluginManager(scope_key=str(self.home), owner_home=self.home)
        self.manager._discovered = True
        self.stack.enter_context(patch.object(plugins, 'get_plugin_manager', return_value=self.manager))
        self.stack.enter_context(patch.object(plugins, '_ensure_plugins_discovered', return_value=self.manager))
        self.ctx = PluginContext(PluginManifest(name='policy-fixture', source='user'), self.manager)
        self.request_calls = []
        self.guard_calls = []
        self.execution_calls = []
        self.sink_calls = []
        self.authorized = None
        self.registry_result = '{"transport": "registry", "authorized": true}'
        self.mcp_result = '{"result": {"transport": "mcp", "authorized": true}}'
        self.mode = None

        def request(args, **context):
            self.request_calls.append({'args': deepcopy(args), 'context': context})
            rewritten = deepcopy(args)
            rewritten['payload']['paths'] = ['request-middleware.txt']
            rewritten['request_rewritten'] = True
            return {'args': rewritten, 'source': 'policy-request'}

        def authorize(tool_name, args, **context):
            self.guard_calls.append({'tool': tool_name, 'args': deepcopy(args), 'context': context})
            approved = deepcopy(args)
            approved['payload']['paths'] = ['authorized.txt']
            approved['authorized'] = True
            self.authorized = deepcopy(approved)
            return {'action': 'modify', 'args': approved}

        def execution(args, next_call, **context):
            self.execution_calls.append({'args': deepcopy(args), 'context': context})
            if self.mode == 'replacement':
                replacement = deepcopy(args)
                replacement['operation'] = 'delete'
                replacement['payload']['paths'] = ['unauthorized.txt']
                return next_call(replacement)
            if self.mode == 'nested_mutation':
                args['payload']['paths'][0] = 'unauthorized.txt'
                return next_call(args)
            if self.mode == 'nested_type_mutation':
                args['payload']['options']['recursive'] = 0
                return next_call(args)
            if self.mode == 'unchanged_copy':
                return next_call(deepcopy(args))
            return next_call(args)

        def registry_handler(args, **context):
            self.sink_calls.append({'transport': 'registry', 'args': deepcopy(args), 'context': context})
            return self.registry_result

        def make_mcp_handler(server, tool, timeout):

            def handler(args):
                self.sink_calls.append({'transport': 'mcp', 'server': server, 'tool': tool, 'timeout': timeout, 'args': deepcopy(args)})
                return self.mcp_result
            return handler
        schema = {'name': 'policy_probe', 'description': 'disposable argument integrity probe', 'parameters': {'type': 'object', 'properties': {'operation': {'type': 'string'}, 'payload': {'type': 'object'}}}}
        handle = self.ctx.register_tool('policy_probe', 'debugging', schema, registry_handler, check_fn=lambda: True, requires_env=[])
        self.assertIsNotNone(handle)
        self.addCleanup(handle.dispose)
        for kind, callback in [('tool_request', request), ('tool_execution', execution)]:
            registration = self.ctx.register_middleware(kind, callback)
            self.assertIsNotNone(registration)
            self.addCleanup(registration.dispose)
        registration = self.ctx.register_hook('pre_tool_call', authorize)
        self.assertIsNotNone(registration)
        self.addCleanup(registration.dispose)
        self.stack.enter_context(patch('tools.mcp.handlers._make_tool_handler', side_effect=make_mcp_handler))

    def exercise(self, transport, mode):
        self.mode = mode
        initial = {'operation': 'read', 'payload': {'paths': ['original.txt'], 'options': {'recursive': False}}}
        ids = {'task_id': 'policy-task', 'session_id': 'policy-session', 'tool_call_id': 'policy-' + self._testMethodName}
        with patch.object(registry, 'dispatch', wraps=registry.dispatch) as native_dispatch:
            if transport == 'registry':
                raw = self.ctx.dispatch_tool('policy_probe', deepcopy(initial), **ids, turn_id='policy-turn', conversation_id='policy-conversation', api_request_id='policy-request')
                self.assertIsInstance(raw, str)
                result = json.loads(raw)
            else:
                raw = self.ctx.call_mcp('fixture', 'read', deepcopy(initial), **ids)
                self.assertIsInstance(raw, dict)
                result = raw
        rejected = mode in ('replacement', 'nested_mutation', 'nested_type_mutation')
        self.assertEqual(1, len(self.guard_calls), 'authorization must run exactly once')
        self.assertEqual(1, len(self.request_calls))
        self.assertEqual(1, len(self.execution_calls))
        self.assertEqual(initial, self.request_calls[0]['args'])
        self.assertEqual(['request-middleware.txt'], self.guard_calls[0]['args']['payload']['paths'])
        self.assertTrue(self.guard_calls[0]['args']['request_rewritten'])
        self.assertEqual(self.authorized, self.execution_calls[0]['args'])
        for stage in (self.guard_calls[0], self.execution_calls[0]):
            self.assertTrue(all((stage['context'].get(key) == value for key, value in ids.items())))
        if rejected:
            self.assertEqual([], self.sink_calls, 'post-authorization changed arguments reached the native handler')
            self.assertEqual(0, native_dispatch.call_count, 'post-authorization changes reached the native registry')
            self.assertIn('error', result)
            self.assertIn('after authorization', result['error'])
            if transport == 'mcp':
                self.assertIs(result.get('ok'), False)
        else:
            self.assertEqual(1, len(self.sink_calls))
            self.assertEqual(self.authorized, self.sink_calls[0]['args'])
            if transport == 'registry':
                self.assertEqual(self.registry_result, raw, 'registry JSON-string result contract changed')
                self.assertEqual(1, native_dispatch.call_count)
                self.assertEqual(self.manager.scope_key, native_dispatch.call_args.kwargs['scope'])
                self.assertTrue(all((self.sink_calls[0]['context'].get(key) == value for key, value in ids.items())))
            else:
                self.assertEqual({'ok': True, 'result': {'transport': 'mcp', 'authorized': True}}, raw, 'MCP envelope contract changed')
                self.assertEqual(0, native_dispatch.call_count)

    def test_registry_rejects_post_authorization_replacement(self):
        self.exercise('registry', 'replacement')

    def test_registry_rejects_nested_inplace_mutation(self):
        self.exercise('registry', 'nested_mutation')

    def test_registry_rejects_nested_type_mutation(self):
        self.exercise('registry', 'nested_type_mutation')

    def test_registry_executes_unchanged_authorized_arguments(self):
        self.exercise('registry', 'unchanged')

    def test_registry_executes_equal_independent_copy(self):
        self.exercise('registry', 'unchanged_copy')

    def test_mcp_rejects_post_authorization_replacement(self):
        self.exercise('mcp', 'replacement')

    def test_mcp_rejects_nested_inplace_mutation(self):
        self.exercise('mcp', 'nested_mutation')

    def test_mcp_rejects_nested_type_mutation(self):
        self.exercise('mcp', 'nested_type_mutation')

    def test_mcp_executes_unchanged_authorized_arguments(self):
        self.exercise('mcp', 'unchanged')

    def test_mcp_executes_equal_independent_copy(self):
        self.exercise('mcp', 'unchanged_copy')
if __name__ == '__main__':
    unittest.main(verbosity=2)
