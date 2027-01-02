"""A plugin CLI action uses the caller's terminal the same way in either isolation mode."""

import _thread
import argparse
import io
import json
import os
import sys
import threading
import webbrowser

import pytest

from hermes_cli import plugins
from hermes_cli.main import _attach_plugin_cli_command
from hermes_cli.plugin_sdk import cli
from hermes_cli.plugin_sdk.cli_input import open_browser
from hermes_sdk import CliArgument, CliUI, Plugin
from hermes_sdk.testing import TestHost
from tests.waiting import wait_until
from tools.registry import registry

_HEADER = """
import json, os
from pathlib import Path
from hermes_sdk import CliArgument, Plugin
from hermes_sdk.providers import BrowserPageBackend, DelegationProvider
plugin = Plugin()
def save(value): (Path(__file__).parent / 'result.json').write_text(json.dumps([os.getpid(), value]))
"""


@pytest.fixture(params=["in_process", "host"])
def package(tmp_path, monkeypatch, request):
    folder = tmp_path / "plugins" / "desk"
    folder.mkdir(parents=True)
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "empty"))
    (tmp_path / "config.yaml").write_text(f"plugins:\n  enabled: [desk]\n  isolation: {request.param}\n")

    def activate(source: str):
        (folder / "plugin.yaml").write_text("name: desk\nversion: 1.0.0\n")
        (folder / "__init__.py").write_text(_HEADER + source)
        plugins.discover_plugins(force=True)
        return plugins.get_plugin_manager()

    def result():
        pid, value = json.loads((folder / "result.json").read_text())
        assert (pid == os.getpid()) is (request.param == "in_process")
        return value

    yield activate, result
    plugins.get_plugin_manager().unload()


def _parser(*names: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hermes")
    commands = parser.add_subparsers()
    for name in names:
        _attach_plugin_cli_command(commands, plugins.get_plugin_manager()._cli_commands[name])
    return parser


def _run(*argv: str) -> int:
    parsed = _parser(argv[0]).parse_args(argv)
    return parsed.func(parsed)


class _Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.fixture
def terminal(monkeypatch):
    """The two ends of a real terminal, with this process on the inner one."""
    import pty

    outer, inner = pty.openpty()
    with open(inner, encoding="utf-8", closefd=False) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        monkeypatch.setattr(sys, "stdout", _Tty())
        yield outer, inner
        monkeypatch.undo()
    os.close(outer)
    os.close(inner)


def _line_mode(fd: int) -> bool:
    import termios

    return bool(termios.tcgetattr(fd)[3] & termios.ICANON)


def test_styled_lines_use_hermes_own_printing(package, monkeypatch, capsys):
    activate, _ = package
    assert not activate("""
@plugin.cli_command('say')
def say(ctx, args):
    ctx.echo('plain')
    for style in ('info', 'success', 'warning', 'error', 'header'):
        ctx.echo(style, style=style)
    try:
        ctx.echo('x', style='loud')
    except ValueError as exc:
        ctx.echo(str(exc))
""").failed_loads()
    monkeypatch.setattr("hermes_cli.colors.should_use_color", lambda: True)
    capsys.readouterr()
    assert _run("say") == 0
    assert capsys.readouterr().out == (
        "plain\n\033[2m  info\033[0m\n\033[32m✓ success\033[0m\n\033[33m⚠ warning\033[0m\n"
        "\033[31m✗ error\033[0m\n\033[33m\n  header\033[0m\nUnknown CLI style: loud\n")


_ASK = """
@plugin.cli_command('ask')
def ask(ctx, args): save([ctx.interactive, ctx.ui.interactive])
"""


@pytest.mark.parametrize("stdin, stdout, expected", [
    (_Tty, _Tty, True), (io.StringIO, _Tty, False), (_Tty, io.StringIO, False)])
def test_interactive_is_the_callers_terminal(package, monkeypatch, stdin, stdout, expected):
    activate, result = package
    activate(_ASK)
    monkeypatch.setattr(sys, "stdin", stdin())
    monkeypatch.setattr(sys, "stdout", stdout())
    assert _run("ask") == 0
    assert result() == [expected, expected]


_READ = """
@plugin.cli_command('load', arguments=(CliArgument('--raw', flag=True), CliArgument('--max', kind=int, default=1048576),
                                       CliArgument('--confirm', flag=True)))
def load(ctx, args):
    sure = ctx.ui.confirm('Sure?') if args['confirm'] else None
    try:
        text = ctx.ui.read_input(raw=args['raw'], max_bytes=args['max'])
    except ValueError as exc:
        text = [str(exc)]
    save([sure, text])
"""


def test_piped_input_is_read_to_its_end_within_the_limit(package, monkeypatch):
    activate, result = package
    activate(_READ)

    def pipe(data: bytes, *argv: str):
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(data), encoding="utf-8"))
        assert _run("load", *argv) == 0
        return result()

    long_line = "é" * 5000
    assert pipe(f"{long_line}\nend".encode()) == [None, f"{long_line}\nend"]
    assert pipe(b"piped", "--raw") == [None, "piped"]
    # The prompt buffers the whole pipe; the rest still reaches read_input.
    assert pipe(b"y\nbody\n", "--confirm") == [True, "body\n"]
    assert pipe("éé".encode(), "--max", "4") == [None, "éé"]
    assert pipe("éé".encode(), "--max", "3") == [None, ["Input is longer than 3 bytes"]]
    assert pipe(b"") == [None, ""]
    assert pipe(b"x", "--max", "0") == [None, ["max_bytes must be a positive integer"]]


@pytest.mark.platforms("posix")
def test_a_long_paste_arrives_whole_and_an_oversized_one_never_leaks(package, terminal):
    activate, result = package
    activate(_READ)
    outer, inner = terminal

    def paste(data: bytes, *argv: str):
        def feed() -> None:
            wait_until(lambda: not _line_mode(inner), timeout=30)
            for start in range(0, len(data), 512):
                os.write(outer, data[start:start + 512])

        writer = threading.Thread(target=feed, daemon=True)
        writer.start()
        assert _run("load", "--raw", *argv) == 0
        writer.join(timeout=30)
        assert _line_mode(inner)
        return result()[1]

    line = "a" * 20_000
    assert paste(f"{line}\r{line}\x04".encode()) == f"{line}\n{line}"
    assert paste(f"{line}\nrm -rf x\n\x04".encode(), "--max", "10") == ["Input is longer than 10 bytes"]
    import select
    assert not select.select([inner], [], [], 0)[0]


@pytest.mark.platforms("posix")
def test_typed_input_ends_at_ctrl_d_without_raw(package, terminal):
    activate, result = package
    activate(_READ)
    os.write(terminal[0], b"one\ntwo\n\x04")
    assert _run("load") == 0
    assert result() == [None, "one\ntwo\n"]


@pytest.mark.platforms("posix")
def test_ctrl_c_ends_a_raw_read_and_restores_the_terminal(package, terminal):
    activate, result = package
    activate(_READ)
    outer, inner = terminal

    def press() -> None:
        wait_until(lambda: not _line_mode(inner), timeout=30)
        os.write(outer, b"half")
        _thread.interrupt_main()

    threading.Thread(target=press, daemon=True).start()
    assert _run("load", "--raw") == 0
    assert result() == [None, ""] and _line_mode(inner)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("ending", ["second Ctrl-C", "failure"])
def test_the_terminal_is_restored_when_the_command_ends_before_its_raw_read(monkeypatch, terminal, ending):
    """The reading thread sleeps through the end of the command, as when a second Ctrl-C comes at once."""
    import select
    import termios

    outer, inner = terminal
    before = termios.tcgetattr(inner)
    monkeypatch.setattr("hermes_cli.plugin_sdk.cli_input._POLL_SECS", 30)
    readers: list[threading.Thread] = []
    # Line mode goes off before the reader's last look at the command's end: only a reader past that sleeps through it.
    asleep, wait_for_input = threading.Event(), select.select

    def sleeping_select(*args):
        asleep.set()
        return wait_for_input(*args)

    monkeypatch.setattr(select, "select", sleeping_select)

    def handler(values, *, cli_read_input, cli_wait, **others):
        reader = threading.Thread(target=cli_read_input, args=(True, 100), daemon=True)
        readers.append(reader)
        reader.start()
        assert asleep.wait(30) and not _line_mode(inner)
        if ending == "failure":
            raise RuntimeError("the plugin process died")
        _thread.interrupt_main()
        assert cli_wait(30)
        _thread.interrupt_main()
        reader.join()

    with pytest.raises((SystemExit, RuntimeError)) as ended:
        cli.run_action(argparse.Namespace(_plugin_arguments=(), _plugin_action=handler))
    assert readers[0].is_alive() and termios.tcgetattr(inner) == before
    assert ending == "failure" or getattr(ended.value, "code", None) == 130
    os.write(outer, b"late\n")  # wakes the reader, which must leave the terminal as it is
    readers[0].join(timeout=30)
    assert not readers[0].is_alive() and termios.tcgetattr(inner) == before


@pytest.fixture
def opened(monkeypatch):
    pages: list[str] = []
    monkeypatch.setattr("hermes_cli.auth_device_flow._is_remote_session", lambda: False)
    monkeypatch.setattr("hermes_cli.auth_device_flow._can_open_graphical_browser", lambda: True)
    monkeypatch.setattr(webbrowser, "open", lambda url: pages.append(url) or True)
    return pages


def test_a_page_opens_in_the_callers_browser_only_when_someone_is_there(package, monkeypatch, opened):
    activate, result = package
    activate("""
@plugin.cli_command('visit')
def visit(ctx, args):
    save([ctx.ui.open_browser(url) for url in ('https://example.com/a', 'file:///etc/passwd', 'javascript:alert(1)')])
""")
    monkeypatch.setattr(sys, "stdin", _Tty())
    monkeypatch.setattr(sys, "stdout", _Tty())
    assert _run("visit") == 0
    assert result() == [True, False, False] and opened == ["https://example.com/a"]
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    assert _run("visit") == 0
    assert result() == [False, False, False] and len(opened) == 1


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "javascript:alert(1)", "data:text/html,x", "example.com", "", "https://", "https:///x",
    "java\nscript:x", "https://example.com/\nx", "https://a b", "https://[", "--version", None])
def test_only_web_pages_open(opened, url):
    assert open_browser(url) is False and not opened


def test_a_remote_session_or_failing_browser_opens_nothing(opened, monkeypatch):
    def fail(url: str) -> bool:
        raise webbrowser.Error("none")

    assert open_browser("HTTP://example.com") is True
    monkeypatch.setattr(webbrowser, "open", fail)
    assert open_browser("http://example.com") is False
    monkeypatch.setattr("hermes_cli.auth_device_flow._is_remote_session", lambda: True)
    monkeypatch.setattr(webbrowser, "open", opened.append)
    assert open_browser("http://example.com") is False and len(opened) == 1


def test_setup_flows_get_the_same_terminal(monkeypatch, opened):
    monkeypatch.setattr(sys, "stdin", _Tty())
    monkeypatch.setattr(sys, "stdout", _Tty())
    ui = cli.terminal_ui()
    assert ui.interactive and ui.open_browser("https://example.com")
    monkeypatch.setattr(sys, "stdin", io.StringIO("typed"))
    assert not cli.terminal_ui().interactive and ui.read_input() == "typed"


def test_a_ui_built_without_the_new_parts_stays_usable():
    ui = CliUI(*[lambda *args: None] * 5)
    assert ui.interactive is False and ui.open_browser("https://example.com") is False
    with pytest.raises(RuntimeError, match="no terminal input"):
        ui.read_input()
    plugin = Plugin()

    @plugin.cli_command("hi")
    def hi(ctx, args):
        ctx.echo("done", style="success")
        return str(ctx.interactive)

    with TestHost(plugin) as host:
        assert host.run_command("hi") == "False" and host.echoed == ["done"]
    with TestHost(plugin, ui=CliUI(*[lambda *args: None] * 5, interactive=True)) as host:
        assert host.run_command("hi") == "True"


def test_aliases_and_hidden_options_reach_the_same_handler(package, capsys):
    activate, result = package
    assert not activate("""
FIELDS = (CliArgument('--yes', 'Skip questions', flag=True, aliases=('-y', '--assume-yes')),
          CliArgument('-n', kind=int, aliases=('--count',)),
          CliArgument('--color', flag=True, negatable=True, aliases=('--colour',)),
          CliArgument('--from-setup', 'Internal', flag=True, hidden=True))

@plugin.cli_command('claw', aliases=('claws',))
def claw(ctx, args): save('claw')

@plugin.cli_command('claw cleanup', 'Tidy', arguments=FIELDS, aliases=('clean',))
def cleanup(ctx, args): save(args if isinstance(args, dict) else dict(args))
""").failed_loads()
    unset = {"yes": False, "n": None, "color": None, "from_setup": False}
    for argv, expected in (
        (("claw", "cleanup"), {}), (("claw", "clean", "-y"), {"yes": True}),
        (("claws", "clean", "--assume-yes", "--count", "3"), {"yes": True, "n": 3}),
        (("claw", "clean", "--no-colour", "--from-setup"), {"color": False, "from_setup": True}),
    ):
        assert _run(*argv) == 0
        assert result() == unset | expected
    assert _run("claws") == 0 and result() == "claw"
    capsys.readouterr()
    with pytest.raises(SystemExit):
        _parser("claw").parse_args(["claw", "cleanup", "--help"])
    page = capsys.readouterr().out
    assert "-y" in page and "Skip questions" in page
    assert "setup" not in page and "Internal" not in page and "SUPPRESS" not in page


@pytest.mark.parametrize("options", [
    {"name": "target", "aliases": ("-t",)}, {"name": "target", "hidden": True}, {"name": "--yes", "aliases": ("yes",)},
    {"name": "--yes", "aliases": ("-p",)}, {"name": "--yes", "aliases": ("--help",)}, {"name": "--yes", "aliases": ("--yes",)},
    {"name": "--yes", "aliases": ("-y", "-y")}, {"name": "--yes", "aliases": ("--bad name",)}])
def test_unusable_option_aliases_are_refused(options):
    with pytest.raises(ValueError):
        CliArgument(**options)


def test_colliding_aliases_are_refused():
    def handler(ctx, args):
        del ctx, args

    with pytest.raises(TypeError):
        CliArgument("--yes", aliases="-y")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Plugin().cli_command("a", aliases="b")
    with pytest.raises(ValueError, match="-y is declared twice"):
        Plugin().cli_command("a", arguments=(CliArgument("--yes", aliases=("-y",)), CliArgument("-y")))(handler)
    parent = Plugin()
    parent.cli_command("a", arguments=(CliArgument("--yes", aliases=("-y",)),))(handler)
    with pytest.raises(ValueError, match="parent command"):
        parent.cli_command("a b", arguments=(CliArgument("--you", aliases=("-y",)),))(handler)
    for name, aliases in (("fish ls", ()), ("fish x", ("ls",)), ("fish ls deep", ()), ("fish y", ("z", "z"))):
        plugin = Plugin()
        plugin.cli_command("fish list", aliases=("ls",))(handler)
        with pytest.raises(ValueError, match="already a command"):
            plugin.cli_command(name, aliases=aliases)(handler)
    with pytest.raises(ValueError, match="Invalid extension name"):
        Plugin().cli_command("fish list", aliases=("fish ls",))(handler)


_PAGES = """
class Pages(BrowserPageBackend):
    name = 'desk'
    def has_page(self, task_id): return False
    def evaluate(self, task_id, expression, *, secret): return None

@plugin.tool
def desk_tool() -> str:
    \"\"\"Work without the page backend.\"\"\"
    return 'ok'
"""


@pytest.mark.parametrize("declared", ["Pages()", "lambda services: Pages()"])
def test_a_refused_optional_provider_leaves_the_tools(package, caplog, declared):
    activate, _ = package
    manager = activate(_PAGES + f"group = Plugin()\ngroup.provider({declared}, optional=True)\nplugin.include(group)\n")
    assert not manager.failed_loads()
    assert "ok" in registry.dispatch("desk_tool", {})
    manager = activate(_PAGES + f"plugin.provider({declared})\n")
    assert len(manager.failed_loads()) == 1


def test_the_skipped_provider_is_named_in_a_warning(monkeypatch, tmp_path, caplog):
    from hermes_cli.plugin_sdk.activation import Activation
    from hermes_cli.plugins_manifest import PluginManifest
    from hermes_sdk.providers import DelegationProvider

    class Route(DelegationProvider):
        name = "desk"

        def route_task(self, task, config):
            return None

    plugin = Plugin()
    plugin.provider(Route(), optional=True)
    context = plugins.PluginContext(PluginManifest(name="desk", key="desk"), plugins.get_plugin_manager())
    monkeypatch.setattr(context, "register_delegation_provider", lambda provider: None)
    Activation(context).bind(plugin)
    assert "Plugin desk loads without an optional provider: Registration refused for provider desk" in caplog.text
    plugin.provider(lambda services: 1 / 0, optional=True)
    with pytest.raises(ZeroDivisionError):
        Activation(context).bind(plugin)


def test_an_accepted_optional_provider_registers(package):
    from agent import delegation_registry

    activate, _ = package
    assert not activate("""
class Route(DelegationProvider):
    name = 'desk'
    def route_task(self, task, config): return None
plugin.provider(Route(), optional=True)
""").failed_loads()
    assert delegation_registry.get_provider("desk") is not None
