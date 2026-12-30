"""SDK extension declarations reach the native readers in either isolation mode."""

import _thread
import argparse
import asyncio
import io
import json
import os
import signal
import sys
import threading
from typing import Any

import pytest

from agent import (
    context_references,
    delegation_registry,
    memory_manager,
    transcription_registry,
    tts_registry,
    web_search_registry,
)
from agent.secret_sources.registry import get_source
from hermes_cli import plugins
from hermes_cli.main import _attach_plugin_cli_command
from hermes_cli.plugin_command_dispatch import invoke_plugin_command
from hermes_cli.plugin_rpc import plugin_rpc_handler
from hermes_cli.plugin_validate import validate_plugin_dir
from plugins import context_engine, memory
from tools.registry import registry

# The TTS registry exports its methods dynamically.
voices: Any = tts_registry


@pytest.fixture(params=["in_process", "host"])
def package(tmp_path, monkeypatch, request):
    folder = tmp_path / "plugins" / "soundcheck"
    folder.mkdir(parents=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    (tmp_path / "config.yaml").write_text(
        f"plugins:\n  enabled: [soundcheck]\n  isolation: {request.param}\nmemory:\n  provider: soundcheck\nweb:\n  search_backend: sdk-web\n"
    )

    def activate(source: str, manifest: str = "") -> None:
        (folder / "plugin.yaml").write_text(
            "name: soundcheck\nversion: 1.0.0\ndescription: Check audio\n" + manifest
        )
        (folder / "__init__.py").write_text(source)
        report = validate_plugin_dir(folder)
        assert report.ok and not report.warnings, report.to_dict()
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        assert not manager.failed_loads()

    def expected_pid() -> int:
        manager = plugins.get_plugin_manager()
        if request.param == "in_process":
            return os.getpid()
        pid = manager._plugin_host().info["pid"]
        assert pid and pid != os.getpid()
        return pid

    yield folder, activate, expected_pid
    plugins.get_plugin_manager().unload()


_SOUND = """
import json, os
from pathlib import Path
from hermes_sdk import Plugin, CliArgument, CliResult, CommandContext
from hermes_sdk.providers import TTSProvider, TranscriptionProvider, TranscriptionStreamSession

plugin = Plugin()
controls = Plugin()

@controls.command('voice-login', args_hint='<user>')
async def login(ctx: CommandContext, raw: str):
    ctx.services.settings.set('speaker', raw)
    return json.dumps([os.getpid(), ctx.session_id, ctx.session_key, ctx.platform, ctx.source, raw])

@controls.cli_command('voice-info', arguments=(
    CliArgument('action', choices=('show', 'test'), default='show', optional=True),
    CliArgument('--verbose', flag=True), CliArgument('--seconds', kind=float),
    CliArgument('--tag', repeat=True),
))
def info(ctx, args):
    if args['action'] == 'test':
        return CliResult('voice test failed', 3)
    return json.dumps([os.getpid(), ctx.services.settings.get('speaker'), args,
                       ctx.services.has_provider('tts', 'sdk-voice'),
                       ctx.services.has_provider('transcription', 'sdk-voice')])

controls.skill('listen', 'guide/SKILL.md', 'Check speaker settings')

class Voice(TTSProvider):
    name = 'sdk-voice'
    def __init__(self, services): self.services = services
    def synthesize(self, text, output_path, **options):
        if error := self.services.policy.check_write(output_path):
            return error
        speaker = self.services.settings.get('speaker')
        Path(output_path).write_text(f'{os.getpid()}:{speaker}:{text}')
        return output_path

class Stream(TranscriptionStreamSession):
    def push_audio(self, chunk): self.size = len(chunk)
    def finalize(self): return {'transcript': f'{os.getpid()}:{self.size}'}

class Listener(TranscriptionProvider):
    streaming_capable = True
    def open_stream_session(self, **options): return Stream()
    name = 'sdk-listener'
    def __init__(self, services): self.services = services
    def transcribe(self, file_path, **options):
        error = self.services.policy.check_read(Path(file_path))
        return {'success': not error, 'speaker': self.services.settings.get('speaker')}

controls.speech(Voice)
controls.speech(Listener)
plugin.include(controls)

@plugin.tool(available=lambda: False)
def unavailable_voice():
    return 'not signed in'
"""


def test_commands_provider_and_skill_survive_hidden_tool(package, capsys):
    folder, activate, expected_pid = package
    skill = folder / "guide" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text(
        "---\nname: listen\ndescription: Check speaker settings\n---\nTest sound"
    )
    activate(_SOUND, "provides_tools: [unavailable_voice]\n")
    pid = expected_pid()
    manager = plugins.get_plugin_manager()
    assert registry.get_definitions({"unavailable_voice"}) == []
    handler = plugins.get_plugin_command_handler("voice-login")
    assert handler is not None
    reply = asyncio.run(
        invoke_plugin_command(
            handler,
            "Ada",
            session_id="chat",
            session_key="k",
            platform="cli",
            source="tui",
        )
    )
    assert json.loads(reply) == [pid, "chat", "k", "cli", "tui", "Ada"]
    parser = argparse.ArgumentParser()
    _attach_plugin_cli_command(
        parser.add_subparsers(dest="command"), manager._cli_commands["voice-info"]
    )
    parsed = parser.parse_args(
        ["voice-info", "--verbose", "--seconds", "1.5", "--tag", "a", "--tag", "b"]
    )
    capsys.readouterr()
    parsed.func(parsed)
    assert json.loads(capsys.readouterr().out) == [
        pid,
        "Ada",
        {"action": "show", "verbose": True, "seconds": 1.5, "tag": ["a", "b"]},
        True,
        False,
    ]
    failed = parser.parse_args(["voice-info", "test"])
    with pytest.raises(SystemExit) as stopped:
        failed.func(failed)
    assert stopped.value.code == 3 and capsys.readouterr().out == "voice test failed\n"
    for invalid in (["voice-info", "listen"], ["voice-info", "--seconds", "soon"]):
        with pytest.raises(SystemExit) as rejected:
            parser.parse_args(invalid)
        assert rejected.value.code == 2
    assert manager.find_plugin_skill("soundcheck:listen") == skill
    voice = voices.get_provider("sdk-voice")
    assert voice is not None
    audio = folder / "result"
    voice.synthesize("hi", str(audio))
    assert audio.read_text() == f"{pid}:Ada:hi"
    listener = transcription_registry._registry.get_provider("sdk-listener")
    assert listener is not None
    stream = listener.open_stream_session()
    stream.push_audio(b"abcd")
    assert stream.finalize() == {"transcript": f"{pid}:4"}
    assert listener.transcribe(str(audio)) == {"success": True, "speaker": "Ada"}
    protected = str(folder.parents[1] / ".env")
    assert not listener.transcribe(protected)["success"]
    assert "denied" in voice.synthesize("hi", protected)
    assert manager.unload("soundcheck")
    assert voices.get_provider("sdk-voice") is None
    assert manager.find_plugin_skill("soundcheck:listen") is None
    assert "voice-info" not in manager._cli_commands
    assert plugins.get_plugin_command_handler("voice-login") is None


def _cli(*names: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    for name in names:
        _attach_plugin_cli_command(commands, plugins.get_plugin_manager()._cli_commands[name])
    return parser


def test_nested_cli_commands_parse_locally_and_exit_with_status(package, capsys):
    _, activate, expected_pid = package
    activate("""
import json, os
from hermes_sdk import Plugin, CliArgument, CliResult
plugin = Plugin()

@plugin.cli_command('yard quiet')
def quiet(ctx, args): pass

@plugin.cli_command('yard', 'Route models', arguments=(CliArgument('--json', flag=True),))
def status(ctx, args): return json.dumps(['status', os.getpid(), args])

@plugin.cli_command('yard pin', arguments=(CliArgument('tier', choices=('local', 'cloud')),))
def pin(ctx, args): return json.dumps(['pin', args])

@plugin.cli_command('yard preset configure', arguments=(CliArgument('name', optional=True),
    CliArgument('--set', repeat=True), CliArgument('--bounded', flag=True, negatable=True)))
def configure(ctx, args):
    if args['name'] == 'gone':
        return CliResult('no such preset', 4)
    return json.dumps(['configure', args])
""")
    pid = expected_pid()
    parser = _cli("yard")

    def run(*argv: str) -> list:
        parsed = parser.parse_args(argv)
        capsys.readouterr()
        assert parsed.func(parsed) == 0
        return json.loads(capsys.readouterr().out)

    assert run("yard") == ["status", pid, {"json": False}]
    assert run("yard", "--json", "pin", "cloud") == ["pin", {"json": True, "tier": "cloud"}]
    assert run("yard", "preset", "configure", "fast", "--set", "a=1", "--set", "b=2", "--no-bounded") == [
        "configure", {"json": False, "name": "fast", "set": ["a=1", "b=2"], "bounded": False}]
    assert run("yard", "preset", "configure") == [
        "configure", {"json": False, "name": None, "set": None, "bounded": None}]
    quiet = parser.parse_args(["yard", "quiet"])
    assert quiet.func(quiet) == 0 and not capsys.readouterr().out
    missing = parser.parse_args(["yard", "preset", "configure", "gone"])
    with pytest.raises(SystemExit) as failed:
        missing.func(missing)
    assert failed.value.code == 4 and capsys.readouterr().out == "no such preset\n"
    for invalid in (["yard", "pin", "moon"], ["yard", "preset"], ["yard", "extra"]):
        with pytest.raises(SystemExit) as rejected:
            parser.parse_args(invalid)
        assert rejected.value.code == 2


def test_cli_pickers_use_the_calling_terminal(package, monkeypatch, capsys):
    _, activate, _ = package
    activate("""
import json
from hermes_sdk import Choice, Plugin
plugin = Plugin()
@plugin.cli_command('pick')
def pick(ctx, args):
    choices = [Choice('a', 'Alpha'), Choice('b', 'Bravo')]
    ui = ctx.ui
    return json.dumps([ui.choose('Pick', choices, selected='b'),
                       ui.checklist('Keep', choices, selected=['a']),
                       ui.ask('Key', secret=True), ui.confirm('Save?', default=True),
                       ui.prompt_model(['fast', 'deep'], current='fast')])
""")
    monkeypatch.setattr('hermes_cli.curses_ui.curses_single_select', lambda title, rows, selected: selected)
    monkeypatch.setattr('hermes_cli.curses_ui.curses_checklist', lambda title, rows, selected, **kw: {0, 1} - selected)
    monkeypatch.setattr('hermes_cli.cli_output.masked_secret_prompt', lambda _: 'hidden')
    monkeypatch.setattr('hermes_cli.cli_output.line_input', lambda _: '')
    monkeypatch.setattr('hermes_cli.auth_model_picker.prompt_model_selection', lambda models, **kw: models[-1])
    parsed = _cli('pick').parse_args(['pick'])
    capsys.readouterr()
    assert parsed.func(parsed) == 0
    assert json.loads(capsys.readouterr().out) == ['b', ['b'], 'hidden', True, 'deep']


def test_nested_tool_inherits_the_callers_selection_and_stop_signal(package, monkeypatch):
    from tools.calls import handle_function_call
    from tools.context import set_interrupt

    folder, activate, _ = package
    sibling = folder.parent.parent / "profiles" / "bravo"
    sibling.mkdir(parents=True)
    (sibling / "config.yaml").write_text("{}")
    monkeypatch.setenv("HERMES_KANBAN_TASK", "test-task")
    activate("""
from hermes_sdk import Plugin, ToolCall, tool
from hermes_sdk.hooks import ToolBlock
plugin = Plugin()
@plugin.on(tool.before_call)
def guard(ctx, event):
    if event.tool_name == 'inner' and event.args.get('deny'): return ToolBlock('refused')
@plugin.tool
def inner(ctx: ToolCall, deny: bool = False):
    s = ctx.services
    return [ctx.session_id, ctx.interrupted, s.profile, s.profiles.names, s.process_role]
@plugin.tool
def outer(ctx: ToolCall, deny: bool = False): return ctx.services.tools.call('inner', {'deny': deny})
""", 'provides_tools: [outer, inner]\nprovides_hooks: [pre_tool_call]\n')

    def call(*allowed, deny=False):
        return json.loads(handle_function_call('outer', {'deny': deny}, session_id='s1', enabled_tools=list(allowed)))

    assert 'error' in call('outer')
    assert 'refused' in call('outer', 'inner', deny=True)['error']
    assert call('outer', 'inner') == ['s1', False, 'default', ['default', 'bravo'], 'worker']
    plugins.set_thread_tool_whitelist({'outer'})
    try:
        assert 'error' in call('outer', 'inner')
    finally:
        plugins.clear_thread_tool_whitelist()
    set_interrupt(True)
    try:
        assert call('outer', 'inner')[1] is True
    finally:
        set_interrupt(False)


def test_factory_and_background_work_follow_activation(package):
    from tests.waiting import wait_until

    folder, activate, expected_pid = package
    activate("""
import asyncio, os
from hermes_sdk import Plugin
from hermes_sdk.providers import DelegationProvider
feature = Plugin()
class Routes(DelegationProvider):
    name = 'service-route'
    def __init__(self, services): self.services = services
    def route_task(self, task, config):
        return {'profile': self.services.profile, 'pid': os.getpid()}
feature.provider(Routes)
plugin = Plugin()
plugin.include(feature)
@plugin.setup
def start(ctx):
    async def watch():
        marker = ctx.services.profile_home / 'state'
        try:
            marker.write_text(asyncio.current_task().get_name())
            await asyncio.Event().wait()
        finally:
            marker.write_text('stopped')
    ctx.spawn(watch(), name='watching')
""")
    marker = folder.parents[1] / "state"
    wait_until(lambda: marker.exists() and marker.read_text() == "watching")
    routes = delegation_registry.get_active_provider({"backend": "service-route"})
    assert routes.route_task({}, {}) == {"profile": "default", "pid": expected_pid()}
    assert plugins.get_plugin_manager().unload("soundcheck")
    wait_until(lambda: marker.read_text() == "stopped")


class _Terminal(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self._written = threading.Condition()

    def write(self, text: str) -> int:
        with self._written:
            count = super().write(text)
            self._written.notify_all()
            return count

    def wait_for(self, line: str) -> None:
        with self._written:
            assert self._written.wait_for(lambda: line in self.getvalue().splitlines(), timeout=60)


def test_cli_lines_show_before_return_and_ctrl_c_stops_the_action(package, monkeypatch):
    folder, activate, expected_pid = package
    activate("""
import os, time
from pathlib import Path
from hermes_sdk import Plugin, CliResult
plugin = Plugin()

@plugin.cli_command('watch')
def watch(ctx, args):
    ctx.echo(f'watching {os.getpid()}')
    return CliResult(f'stopped {ctx.wait()}', 3)

@plugin.cli_command('serve')
def serve(ctx, args):
    ctx.echo('serving')
    ctx.echo(f'stopping {ctx.wait()}')
    for _ in range(600):
        if (Path(__file__).parent / 'release').exists():
            break
        time.sleep(0.05)
    return 'too late'
""")
    pid = expected_pid()
    parser = _cli("watch", "serve")
    terminal = _Terminal()
    monkeypatch.setattr(sys, "stdout", terminal)

    def press_ctrl_c(*after: str) -> None:
        for line in after:
            terminal.wait_for(line)
            if os.name == "posix" and pid != os.getpid():  # POSIX terminals signal the process group
                os.kill(pid, signal.SIGINT)
            _thread.interrupt_main()

    def run(argv: str, *presses: str) -> str | int | None:
        threading.Thread(target=press_ctrl_c, args=presses, daemon=True).start()
        parsed = parser.parse_args([argv])
        with pytest.raises(SystemExit) as stopped:
            parsed.func(parsed)
        return stopped.value.code

    assert run("watch", f"watching {pid}") == 3
    assert terminal.getvalue() == f"watching {pid}\nstopped True\n"
    try:
        assert run("serve", "serving", "stopping True") == 130
        assert terminal.getvalue().endswith("serving\nstopping True\n")
    finally:
        (folder / "release").touch()


def test_memory_instances_belong_to_the_selecting_manager(package):
    _, activate, expected_pid = package
    activate(
        """
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import MemoryProvider

class Notes(MemoryProvider):
    name = 'soundcheck'
    def is_available(self): return True
    def initialize(self, session_id, **kwargs): self.chat = session_id
    def get_tool_schemas(self):
        return [dict(name='read_label', description='Read the label', parameters={'type': 'object', 'properties': {}})]
    def handle_tool_call(self, tool_name, args, **kwargs): return f'{os.getpid()}:{self.chat}'

plugin = Plugin()
plugin.memory(Notes)
""",
        "provides_tools: [read_label]\n",
    )
    owners = []
    try:
        for chat in ("a", "b"):
            owner = memory_manager.MemoryManager()
            owners.append(owner)
            provider = memory.load_memory_provider("soundcheck")
            assert provider is not None
            owner.add_provider(provider)
            owner.initialize_all(session_id=chat)
        pid = expected_pid()
        assert plugins.get_plugin_manager().unload("soundcheck")
        assert [m.handle_tool_call("read_label", {}) for m in owners] == [
            f"{pid}:a",
            f"{pid}:b",
        ]
    finally:
        for owner in owners:
            owner.release_soft()


def test_registered_extensions_reach_their_native_readers(package, monkeypatch):
    from hermes_sdk.context import ContextEngine

    folder, activate, expected_pid = package
    monkeypatch.setattr(context_references, "_context_reference_providers", {})
    monkeypatch.setattr(context_references, "_context_reference_owners", {})
    activate("""
import os
from hermes_sdk import Plugin
from hermes_sdk.providers import (ContextCompletionItem, ContextEngine, ContextReferenceProvider,
    DelegationProvider, FetchResult, SecretSource, WebSearchProvider)

class Route(DelegationProvider):
    name = 'sdk-route'
    def route_task(self, task, config): return {'model': task['option'], 'pid': os.getpid()}

class Web(WebSearchProvider):
    name = 'sdk-web'
    def is_available(self): return True
    def search(self, query, limit=5): return {'text': query, 'pid': os.getpid()}

class Engine(ContextEngine):
    name = 'soundcheck'
    def update_from_response(self, usage): self.last_prompt_tokens = usage['prompt_tokens']
    def should_compress(self, prompt_tokens=None): return self.last_prompt_tokens > 5
    def compress(self, messages, **kwargs): return [{'role': 'user', 'content': str(os.getpid())}]

class Note(ContextReferenceProvider):
    prefix = 'sdkref'
    async def autocomplete(self, query, *, limit=10): return [ContextCompletionItem(text=query)]
    async def expand(self, target): return f'Note {target} by {os.getpid()}'

class Source(SecretSource):
    name = 'sdk_source'
    def fetch(self, cfg, home_path): return FetchResult(warnings=[str(os.getpid())])

plugin = Plugin()
for instance in (Route(), Web(), Note(), Source()): plugin.provider(instance)
plugin.provider(lambda services: Engine())
plugin.auxiliary_task('sdk_audio', display_name='Audio', description='Choose a voice', defaults={'timeout': 37})

@plugin.rpc('voice.name')
def voice(ctx, params): return [ctx.session_id, params['name'], os.getpid()]
""")
    pid = expected_pid()
    router = delegation_registry.get_active_provider({"backend": "sdk-route"})
    assert router.route_task({"option": "fast"}, {}) == {"model": "fast", "pid": pid}
    web = web_search_registry.get_active_search_provider()
    assert web and web.search("abc") == {"text": "abc", "pid": pid}
    engine = plugins.get_plugin_context_engine()
    copy = context_engine.load_context_engine("soundcheck")
    assert engine and isinstance(copy, ContextEngine)
    clone = engine.clone_for_agent()
    assert isinstance(clone, ContextEngine)
    engine.update_from_response({"prompt_tokens": 6})
    assert engine.should_compress() and not copy.should_compress()
    assert copy.compress([]) == [{"role": "user", "content": str(pid)}]
    expanded = context_references.preprocess_context_references(
        "@sdkref:abc", cwd=folder, context_length=16384
    )
    assert f"Note abc by {pid}" in expanded.message
    reference = context_references.get_context_reference_providers()["sdkref"]
    assert asyncio.run(reference.autocomplete("demo"))[0].text == "demo"
    source = get_source("sdk_source")
    assert source and source.fetch({}, folder).warnings == [str(pid)]
    rpc = plugin_rpc_handler("plugin.soundcheck.voice.name")
    assert rpc and rpc({"name": "Ada"}, session_id="sid") == ["sid", "Ada", pid]
    tasks = {t["key"]: t for t in plugins.get_plugin_auxiliary_tasks()}
    assert tasks["sdk_audio"]["defaults"]["timeout"] == 37
    assert plugins.get_plugin_manager().unload("soundcheck")
    assert plugins.get_plugin_context_engine() is None
    assert get_source("sdk_source") is None
    assert plugin_rpc_handler("plugin.soundcheck.voice.name") is None
    assert not plugins.get_plugin_auxiliary_tasks()
