"""Warning-policy guard contracts over source fixtures and real Git diffs."""
import subprocess
import textwrap
from types import SimpleNamespace

import pytest

from gateway.warning_notifications import render_notification
from scripts import check_warning_notices as guard


def scan(source, path='gateway/example.py'):
    return guard.scan_text(path, textwrap.dedent(source))


@pytest.mark.parametrize('glyph', ['⚠️', '⚠', '❌', '🚫', '⛔', '⏳'])
def test_raw_reply_is_flagged(glyph):
    found = scan(f'def reply():\n    return "{glyph} Refused this message"\n')
    assert len(found) == 1
    assert found[0].line == 2
    assert 'warning_notifications_enabled' in guard.FIX_HINT


@pytest.mark.parametrize('body', [
    'return DiagnosticText("⚠️ failed")',
    'return TerminalFailureText("⚠️ failed")',
    'await adapter.emit_warning(chat, "⚠️ failed")',
    'await adapter.emit_media_warning(chat, "⚠️ failed")',
    'return adapter.warning_text("⚠️ failed")',
    'await present_notification(lambda: adapter.send(chat, "⚠️ failed"), platform=platform)',
    'render_notification(lambda: adapter.send(chat, "⚠️ failed"), platform=platform)',
])
def test_controlled_utilities_pass(body):
    assert scan('async def reply():\n    ' + body + '\n') == []


@pytest.mark.parametrize('sink', ['send', 'send_message', 'edit_message', '_send_final_text'])
def test_chat_sinks_resolve_local_and_module_names(sink):
    found = scan(f'''\
        NOTICE = "⚠️ failed"
        async def deliver():
            text = NOTICE
            await adapter.{sink}(chat, text=text)
    ''')
    assert len(found) == 1
    assert found[0].line == 4


@pytest.mark.parametrize('source', [
    'async def reply():\n    if warning_notifications_enabled(platform):\n        return "⚠️ failed"\n',
    'async def reply():\n    if not warning_notifications_enabled(platform):\n        return None\n    return "⚠️ failed"\n',
    'async def reply():\n    text = adapter.warning_text("⚠️ failed")\n    await adapter.send(chat, text)\n',
])
def test_dominating_policy_gate_passes(source):
    assert scan(source) == []


@pytest.mark.parametrize('source', [
    'def reply():\n    warning_notifications_enabled(platform)\n    return "⚠️ failed"\n',
    'def reply():\n    if warning_notifications_enabled(platform):\n        pass\n    return "⚠️ failed"\n',
    'def reply():\n    if not warning_notifications_enabled(platform):\n        return "⚠️ failed"\n',
    'def reply():\n    def unrelated():\n        return warning_notifications_enabled(platform)\n    return "⚠️ failed"\n',
])
def test_unrelated_or_inverted_gate_does_not_hide_sink(source):
    assert scan(source)


def test_marker_requires_a_reason_and_is_a_real_comment():
    assert scan('def reply():\n    return "❌ Not found"  # warning-policy: requested-outcome explicit /find answer\n') == []
    found = scan('def reply():\n    return "❌ Not found"  # warning-policy: requested-outcome\n')
    assert any(f.rule == 'WP002' for f in found)
    assert scan('def reply():\n    return "⚠️ failed # warning-policy: requested-outcome fake"\n')


@pytest.mark.parametrize('path', ['hermes_cli/example.py', 'tests/gateway/test_x.py', 'scripts/example.py', 'apps/docs/example.py'])
def test_non_delivery_paths_ignored(path):
    assert scan('def reply():\n    return "⚠️ failed"\n', path) == []


def test_tool_results_and_terminal_output_are_not_chat_sinks():
    assert scan('def tool():\n    print("⚠️ failed")\n    return "❌ failed"\n', 'tools/example.py') == []
    assert scan('def tool():\n    return {"error": "⚠️ failed"}\n') == []
    assert scan('def reply():\n    logger.warning("⚠️ failed")\n') == []


def test_hourglass_progress_is_not_a_refusal():
    assert scan('async def progress():\n    await adapter.send(chat, "⏳ Working on your answer")\n') == []


def test_fstring_constant_and_changed_source_line():
    source = 'NOTICE = "⚠️ failed"\ndef reply():\n    return f"{NOTICE}: {reason}"\n'
    assert scan(source)
    assert guard.scan_text('gateway/example.py', source, lines={1})
    assert guard.scan_text('gateway/example.py', source, lines={2}) == []


def test_helper_return_is_followed_to_the_actual_sink():
    source = 'def copy():\n    return "⚠️ failed"\nasync def deliver():\n    text = copy()\n    await adapter.send(chat, text)\n'
    found = scan(source, 'tools/delivery.py')
    assert len(found) == 1 and found[0].line == 5
    assert scan(source.replace('adapter.send(chat, text)', 'adapter.emit_warning(chat, text)'), 'gateway/example.py') == []


def test_passthrough_helper_does_not_hide_a_warning_argument():
    assert scan('def copy(text):\n    return text\ndef reply():\n    return copy("⚠️ failed")\n')


def test_imported_constant_reaches_the_reply():
    source = 'from gateway.copy import NOTICE\ndef reply():\n    return NOTICE\n'
    found = guard.scan_text('gateway/example.py', source, reader=lambda path: 'NOTICE = "⚠️ failed"\n' if path == 'gateway/copy.py' else None)
    assert len(found) == 1 and found[0].line == 3


def test_policy_can_rebind_an_existing_warning_alias():
    assert scan('def reply():\n    text = "⚠️ failed"\n    text = adapter.warning_text(text)\n    return text\n') == []


def test_module_constant_can_follow_the_reply_definition():
    assert scan('def reply():\n    return NOTICE\nNOTICE = "⚠️ failed"\n')


def test_conditional_rebinding_does_not_erase_an_unguarded_path():
    assert scan('def reply():\n    text = "⚠️ failed"\n    if condition:\n        text = "ok"\n    return text\n')


def test_arbitrary_wrapper_does_not_count_as_policy():
    assert scan('def reply():\n    return decorate("⚠️ failed")\n')


def test_copy_builders_and_reactions_are_not_chat_sinks():
    assert scan('def build_notice():\n    return "⚠️ failed"\n', 'cron/copy.py') == []
    assert scan('async def done():\n    await self._send_reaction(chat, message, "❌")\n') == []
    assert scan('def startup():\n    return "❌ already running"\n', 'gateway/host_attach.py') == []


def test_constant_only_diff_cannot_hide_behind_an_unchanged_importer(tmp_path):
    def git(*args):
        subprocess.run(['git', *args], cwd=tmp_path, check=True, capture_output=True)
    git('init')
    git('config', 'user.email', 'guard@example.invalid')
    git('config', 'user.name', 'Guard Fixture')
    (tmp_path / 'gateway').mkdir()
    copy = tmp_path / 'gateway' / 'copy.py'
    copy.write_text('NOTICE = "hello"\n', encoding='utf-8')
    (tmp_path / 'gateway' / 'example.py').write_text('from gateway.copy import NOTICE\ndef reply():\n    return NOTICE\n', encoding='utf-8')
    git('add', '.')
    git('commit', '-m', 'fixture')
    copy.write_text('NOTICE = "⚠️ failed"\n', encoding='utf-8')
    assert guard.main(['--base', 'HEAD'], root=tmp_path) == 1


def test_git_diff_clean_then_new_warning_fails(tmp_path, capsys):
    def git(*args):
        return subprocess.run(['git', *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    git('init', '-b', 'main')
    git('config', 'user.email', 'guard@example.invalid')
    git('config', 'user.name', 'Guard Fixture')
    path = tmp_path / 'gateway' / 'example.py'
    path.parent.mkdir()
    path.write_text('def reply():\n    return "hello"\n', encoding='utf-8')
    git('add', '.')
    git('commit', '-m', 'fixture')
    assert guard.main(['--base', 'HEAD', '--head', 'HEAD'], root=tmp_path) == 0
    path.write_text('def reply():\n    return "⚠️ failed"\n', encoding='utf-8')
    assert guard.main(['--base', 'HEAD'], root=tmp_path) == 1
    # A local pre-commit hook passes a tree, not a commit, and may have no remote.
    assert guard.main(['--head', git('write-tree').strip()], root=tmp_path) == 0
    git('add', 'gateway/example.py')
    staged = git('write-tree').strip()
    path.write_text('def reply():\n    return "hello"\n', encoding='utf-8')
    assert guard.main(['--head', staged], root=tmp_path) == 1
    assert guard.main(['--base', 'missing', '--head', staged], root=tmp_path) == 2
    output = capsys.readouterr().out
    assert 'gateway/example.py:2' in output
    assert 'emit_warning' in output


@pytest.mark.parametrize('blank', ['', '\n'], ids=['collision', 'shifted'])
def test_imported_provenance_cannot_borrow_a_local_marker(blank):
    source = ('from gateway.copy import NOTICE\n' + blank +
              'def command():\n'
              '    return "❌ not found" # warning-policy: requested-outcome explicit /find answer\n'
              'def reply():\n'
              '    return NOTICE\n')
    sources = {'gateway/copy.py': '# line 1\n# line 2\nNOTICE = "❌ failed"\n'}
    found = guard.scan_text('gateway/example.py', source, reader=sources.get)
    assert [(f.rule, f.function, f.line) for f in found] == [('WP001', 'reply', 5 + bool(blank))]


def test_foreign_source_line_is_not_a_changed_local_line():
    source = 'from gateway.copy import NOTICE\ndef reply():\n    return NOTICE\n'
    sources = {'gateway/copy.py': '\n' * 8 + 'NOTICE = "⚠️ failed"\n'}
    assert guard.scan_text('gateway/example.py', source, lines={9}, reader=sources.get) == []
    assert len(guard.scan_text('gateway/example.py', source, lines={3}, reader=sources.get)) == 1


def test_imported_source_marker_applies_to_its_own_literal():
    source = 'from gateway.copy import NOTICE\ndef reply():\n    return NOTICE\n'
    sources = {'gateway/copy.py': 'NOTICE = "❌ not found" # warning-policy: requested-outcome explicit /find answer\n'}
    assert guard.scan_text('gateway/example.py', source, reader=sources.get) == []


@pytest.mark.parametrize('presenter', ['present_notification', 'render_notification'])
@pytest.mark.parametrize('diagnostic, flagged', [('', False), (', diagnostic=True', False),
                                               (', diagnostic=False', True), (', diagnostic=0', True),
                                               (', diagnostic=None', True), (', diagnostic=""', True)])
def test_presenter_only_gates_enabled_deferred_callback(presenter, diagnostic, flagged):
    source = ('async def reply(adapter):\n'
              f'    await {presenter}(lambda: adapter.send(chat,"⚠️ failed"),platform=platform{diagnostic})\n')
    assert bool(scan(source)) is flagged


@pytest.mark.parametrize('presenter', ['present_notification', 'render_notification'])
def test_presenter_does_not_gate_an_evaluated_send(presenter):
    assert scan(f'async def reply():\n    await {presenter}(adapter.send(chat, "⚠️ failed"), platform=platform)\n')


def test_other_controlled_ancestor_does_not_gate_an_evaluated_send():
    assert scan('async def reply():\n    DiagnosticText(adapter.send(chat, "⚠️ failed"))\n')


@pytest.mark.parametrize('presenter, keyword', [('present_notification', 'present'), ('render_notification', 'render')])
@pytest.mark.parametrize('callback_style', ['positional', 'keyword'])
def test_presenter_gates_a_function_reference(presenter, keyword, callback_style):
    argument = 'deliver' if callback_style == 'positional' else f'{keyword}=deliver'
    source = ('async def reply():\n'
              '    async def deliver():\n'
              '        await adapter.send(chat, "⚠️ failed")\n'
              f'    await {presenter}({argument}, platform=platform)\n')
    assert scan(source) == []
    assert scan(source.replace('platform=platform)', 'platform=platform, diagnostic=False)'))
    assert scan(source + '    await deliver()\n')


def test_presenter_reference_does_not_exempt_a_different_same_named_function():
    source = ('async def first():\n'
              '    async def deliver():\n        await adapter.send(chat, "⚠️ failed")\n'
              'async def second():\n'
              '    async def deliver():\n        await adapter.send(chat, "OK")\n'
              '    await present_notification(deliver, platform=platform)\n')
    assert scan(source)


def test_awaited_helper_local_reaches_reply():
    source = ('async def make():\n    return "❌ failed"\n'
              'async def reply():\n    v = await make()\n    return v\n')
    found = scan(source)
    assert [(f.rule, f.line) for f in found] == [('WP001', 5)]
    assert scan(source.replace('return v', 'return DiagnosticText(v)')) == []


@pytest.mark.parametrize('gate', ['warning_notifications_enabled(platform)', 'adapter.warning_text("⚠️ failed")'])
def test_gated_reaching_assignment_does_not_require_a_gated_sink(gate):
    source = ('async def reply(adapter):\n    text="OK"\n'
              f'    if {gate}:\n        text="⚠️ failed"\n'
              '    await adapter.send(chat,text)\n')
    assert scan(source) == []
    assert scan(source.replace('text="OK"', 'text="⚠️ earlier failure"'))
    assert scan(source.replace(f'if {gate}:', 'if unrelated:'))


@pytest.mark.parametrize('reply, flagged', [
    ('COMMAND if requested else "⚠️ automatic failure"', True),
    ('"⚠️ automatic failure" if requested else COMMAND', True),
    ('COMMAND', False),
    ('"⚠️ automatic failure"', True),
])
def test_source_exemptions_apply_per_warning_alternative(reply, flagged):
    source = ('from gateway.copy import COMMAND\n'
              'def reply(requested):\n'
              f'    return {reply}\n')
    sources = {'gateway/copy.py': 'COMMAND = "❌ no results" # warning-policy: requested-outcome explicit search answer\n'}
    found = guard.scan_text('gateway/example.py', source, reader=sources.get)
    assert bool(found) is flagged
    if flagged:
        assert [(f.rule, f.line, f.text, f.source_lines) for f in found] == [
            ('WP001', 3, '⚠️ automatic failure', (('gateway/example.py', 3),)),
        ]
    # The sink's own explicit classification still covers the entire reply.
    assert guard.scan_text('gateway/example.py', source.rstrip() +
                           ' # warning-policy: requested-outcome explicit command reply\n', reader=sources.get) == []


@pytest.mark.parametrize('presenter', ['render_notification', 'present_notification'])
@pytest.mark.parametrize('callback, flagged, line', [
    ('def deliver(x=adapter.send("⚠️ early")): pass\n    {presenter}(deliver, {policy})', True, 2),
    ('def deliver(*, x=adapter.send("⚠️ early")): pass\n    {presenter}(deliver, {policy})', True, 2),
    ('{presenter}(lambda x=adapter.send("⚠️ early"): None, {policy})', True, 2),
    ('@adapter.send("⚠️ early")\n    def deliver(): pass\n    {presenter}(deliver, {policy})', True, 2),
    ('def deliver(): adapter.send("⚠️ early")\n    {presenter}(deliver, {policy})', False, None),
    ('{presenter}(lambda: adapter.send("⚠️ early"), {policy})', False, None),
], ids=['named-default', 'keyword-only-default', 'lambda-default', 'decorator', 'named-body', 'lambda-body'])
def test_presenter_only_defers_callback_body(presenter, callback, flagged, line):
    policy = "platform='telegram', user_config={'display': {'suppress_warning_notifications': True}}"
    source = 'def reply(adapter):\n    ' + callback.format(presenter=presenter, policy=policy) + '\n'
    found = scan(source)
    assert [(f.rule, f.line, f.text) for f in found] == ([('WP001', line, '⚠️ early')] if flagged else [])
    if presenter == 'render_notification':
        # Exercise the real synchronous renderer, as in the reviewer probe:
        # definition-time sends happen even when the callback is suppressed.
        sent = []

        def send(text):
            sent.append(text)
            return lambda function: function  # also usable as the decorator fixture

        namespace = {'render_notification': render_notification}
        exec(source, namespace)
        namespace['reply'](SimpleNamespace(send=send))
        assert sent == (['⚠️ early'] if flagged else [])


MARK = '# warning-policy: requested-outcome explicit search result'


@pytest.mark.parametrize('opening, closing', [
    ('    adapter.send(\n', '    )'),
    ('    return (\n', '    )'),
])
@pytest.mark.parametrize('marked', [True, False])
def test_marker_on_closing_delimiter_classifies_multiline_sink(opening, closing, marked):
    source = ('def reply(adapter):\n' + opening + '        "❌ no results"\n'
              + closing + (f'  {MARK}' if marked else '') + '\n')
    assert bool(scan(source)) is not marked


def test_closing_line_marker_stays_with_the_alternative_on_that_line():
    source = ('def reply(adapter, requested):\n'
              '    return (\n'
              '        "⚠️ automatic failure" if not requested\n'
              f'        else "❌ no results")  {MARK}\n')
    assert [(f.rule, f.text) for f in scan(source)] == [('WP001', '⚠️ automatic failure')]


@pytest.mark.parametrize('opening, closing', [
    ('    return (\n', ')'),
    ('    adapter.send(\n', ')'),
])
def test_closing_line_marker_on_imported_alternative_does_not_waive_the_other(opening, closing):
    source = ('from gateway.copy import COMMAND\n'
              'def reply(adapter, requested):\n' + opening +
              '        "⚠️ automatic failure" if not requested\n'
              f'        else COMMAND{closing}  {MARK}\n')
    sources = {'gateway/copy.py': f'COMMAND = "❌ no results"  {MARK}\n'}
    found = guard.scan_text('gateway/example.py', source, reader=sources.get)
    assert [(f.rule, f.text) for f in found] == [('WP001', '⚠️ automatic failure')]
