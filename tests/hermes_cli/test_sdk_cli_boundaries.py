"""Plugin CLI commands keep to their own names, older handlers and Ctrl-C, in either isolation mode."""

import argparse
import ast
import io
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from hermes_cli import main, plugins
from hermes_cli.plugin_isolation import isolation_mode
from hermes_cli.plugin_sdk.cli_input import MAX_READ_BYTES, read_input
from hermes_sdk import CliArgument, Plugin
from hermes_sdk.testing import TestHost


@pytest.fixture(params=["in_process", "host"])
def activate(tmp_path, monkeypatch, request):
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "empty"))

    def load(**sources: str):
        (tmp_path / "config.yaml").write_text(
            f"plugins:\n  enabled: [{', '.join(sources)}]\n  isolation: {request.param}\n")
        for name, source in sources.items():
            folder = tmp_path / "plugins" / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\n")
            (folder / "__init__.py").write_text(source)
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        assert not manager.failed_loads()
        return manager

    yield load
    plugins.get_plugin_manager().unload()


def _commands(**commands: tuple[str, ...]) -> str:
    """A plugin whose commands print their own name; each keyword maps a command to its aliases."""
    return "from hermes_sdk import Plugin\nplugin = Plugin()\n" + "".join(
        f"@plugin.cli_command({name!r}, aliases={aliases!r})\ndef {name}(ctx, args): return ctx.plugin_id + ' {name}'\n"
        for name, aliases in commands.items())


def _run(capsys, monkeypatch, *argv: str) -> str:
    """Run ``hermes *argv`` through the parser the real command line builds."""
    monkeypatch.setattr(sys, "argv", ["hermes", *argv])
    parser, _ = main._build_cli_parser()
    parsed = parser.parse_args(argv)
    capsys.readouterr()
    assert parsed.func(parsed) == 0
    return capsys.readouterr().out.strip()


_ARGUMENTS = """
import os
from hermes_sdk import CliArgument, Plugin

plugin = Plugin()
def show(ctx, args):
    return repr((os.getpid(), args))

plugin.cli_command('desk', arguments=(CliArgument('--scope', required=True, aliases=('-s',)),))(show)
plugin.cli_command('desk resolve', aliases=('fix',), arguments=(
    CliArgument('candidate'),
    CliArgument('--revision', kind=int, required=True),
    CliArgument('--path', required=True),
    CliArgument('--take', choices=('local', 'source', 'delete'), exclusive_group='resolution'),
    CliArgument('--file', exclusive_group='resolution', aliases=('-f',)),
))(show)
plugin.cli_command('desk reporting configure', arguments=(
    CliArgument('--profiles', one_or_more=True, choices=('a', 'b'), default=('a',)),
    CliArgument('--tag', repeat=True, default=('base',)),
    CliArgument('--apply', flag=True),
))(show)
plugin.cli_command('desk approve', arguments=(CliArgument('code', one_or_more=True),))(show)
plugin.cli_command('desk confirm', arguments=(CliArgument('--confirmed', flag=True, required=True),))(show)
"""


def test_declared_argument_shapes_use_the_real_cli(activate, monkeypatch, capsys):
    activate(desk=_ARGUMENTS)
    hosted = isolation_mode() == "host"

    def values(*argv):
        pid, args = ast.literal_eval(_run(capsys, monkeypatch, "desk", "-s", "test", *argv))
        assert (pid != os.getpid()) == hosted
        return args

    assert values("fix", "c1", "--revision", "0", "--path", "x", "--take", "source") == {
        "scope": "test", "candidate": "c1", "revision": 0, "path": "x", "take": "source", "file": None,
    }
    assert values("resolve", "c1", "--revision", "1", "--path", "x", "-f", "edit.txt") == {
        "scope": "test", "candidate": "c1", "revision": 1, "path": "x", "take": None, "file": "edit.txt",
    }
    assert values("reporting", "configure", "--profiles", "b", "a", "--tag", "more", "--apply") == {
        "scope": "test", "profiles": ("b", "a"), "tag": ("base", "more"), "apply": True,
    }
    assert values("reporting", "configure")["profiles"] == ("a",)
    assert values("approve", "123", "456")["code"] == ("123", "456")
    assert values("confirm", "--confirmed")["confirmed"] is True


_FILE_OPERAND = """
import os
from pathlib import Path
from hermes_sdk import CliArgument, Plugin

plugin = Plugin()
@plugin.cli_command('desk resolve', arguments=(
    CliArgument('--file', absolute_path=True, exclusive_group='input', aliases=('-f',)),
    CliArgument('--take', exclusive_group='input'),
    CliArgument('--label'),
))
def resolve(ctx, args):
    file = args['file']
    return repr((os.getcwd(), args, Path(file).read_text() if file is not None else None))
"""


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_absolute_path_operand_uses_the_invoking_cli_directory(tmp_path, mode):
    caller = (tmp_path / "caller").resolve()
    caller.mkdir()
    profile = (tmp_path / "profile").resolve()
    package = profile / "plugins" / "desk"
    package.mkdir(parents=True)
    empty = profile / "empty"
    empty.mkdir()
    (profile / "config.yaml").write_text(f"plugins:\n  enabled: [desk]\n  isolation: {mode}\n")
    (package / "plugin.yaml").write_text("name: desk\nversion: 1.0.0\n")
    (package / "__init__.py").write_text(_FILE_OPERAND)
    (caller / "edit.md").write_text("caller file")
    (profile / "edit.md").write_text("profile file")
    child = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "desk", "resolve", "-f", "edit.md", "--label", "edit.md"],
        cwd=caller,
        env={**os.environ, "HERMES_HOME": str(profile), "HERMES_BUNDLED_PLUGINS": str(empty),
             "PYTHONPATH": str(Path(main.__file__).resolve().parents[1])},
        capture_output=True, text=True, timeout=60, check=False,
    )
    assert child.returncode == 0, child.stderr
    cwd, args, text = ast.literal_eval(child.stdout.strip())
    assert Path(cwd) == (profile if mode == "host" else caller)
    assert args == {"file": str(caller / "edit.md"), "take": None, "label": "edit.md"}
    assert text == "caller file"


def _path_operand_host():
    plugin = Plugin()
    plugin.cli_command("desk", arguments=(CliArgument("--file", absolute_path=True),))(
        lambda ctx, args: args)
    return TestHost(plugin)


def test_absolute_path_operand_offline_preserves_spelling_without_access(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with _path_operand_host() as host:
        # Neither component exists. The parser must neither probe the target nor collapse '..'.
        for operand in ("link/../missing.md", "~/$FILE.md", "./missing.md"):
            assert host.run_command("desk", ["--file", operand]) == {
                "file": os.path.join(os.getcwd(), operand),
            }


def test_absolute_path_operand_offline_only_needs_cwd_for_relative_input(tmp_path, monkeypatch):
    def unavailable():
        raise FileNotFoundError("cwd unavailable")

    with _path_operand_host() as host:
        absolute = os.path.join(str(tmp_path), "link/../missing.md")
        with monkeypatch.context() as patch:
            patch.setattr(os, "getcwd", unavailable)
            assert host.run_command("desk") == {"file": None}
            assert host.run_command("desk", ["--file", absolute]) == {"file": absolute}
            with pytest.raises(argparse.ArgumentError, match="working directory"):
                host.run_command("desk", ["--file", "relative.md"])


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("operand", [r"C:edit.md", r"\edit.md", "/edit.md"])
def test_absolute_path_operand_refuses_ambiguous_windows_paths(operand):
    with _path_operand_host() as host:
        with pytest.raises(argparse.ArgumentError, match="fully qualified"):
            host.run_command("desk", ["--file", operand])


_INHERITED_FLAG = """
import os
from hermes_sdk import CliArgument, Plugin

plugin = Plugin()

def show(ctx, args):
    return repr((os.getpid(), args))

plugin.cli_command('skill-layers', arguments=(
    CliArgument('--json', flag=True, inherited=True, aliases=('-j',)),
    CliArgument('--verbose', flag=True),
))(show)
plugin.cli_command('skill-layers list', arguments=(CliArgument('--all', flag=True),))(show)
plugin.cli_command('skill-layers reports daily')(show)
"""


def test_inherited_flag_placement_uses_the_real_cli(activate, monkeypatch, capsys):
    activate(**{"skill-layers": _INHERITED_FLAG})
    hosted = isolation_mode() == "host"

    def values(*argv):
        pid, args = ast.literal_eval(_run(capsys, monkeypatch, "skill-layers", *argv))
        assert (pid != os.getpid()) == hosted
        return args

    assert values("--json", "list") == {"json": True, "verbose": False, "all": False}
    assert values("list", "--json") == {"json": True, "verbose": False, "all": False}
    assert values("--json", "list", "--json") == {"json": True, "verbose": False, "all": False}
    assert values("list") == {"json": False, "verbose": False, "all": False}
    assert values("--verbose", "list", "--all") == {"json": False, "verbose": True, "all": True}
    assert values("--json") == {"json": True, "verbose": False}
    assert values("--json", "reports", "daily") == {"json": True, "verbose": False}
    assert values("reports", "--json", "daily") == {"json": True, "verbose": False}
    assert values("reports", "daily", "-j") == {"json": True, "verbose": False}
    assert values("reports", "daily") == {"json": False, "verbose": False}

    for misplaced, error in (("--verbose", "--verbose"), ("--json=true", "explicit argument"),
                             ("--no-json", "--no-json")):
        argv = ("skill-layers", "list", misplaced)
        monkeypatch.setattr(sys, "argv", ["hermes", *argv])
        parser, _ = main._build_cli_parser()
        with pytest.raises(SystemExit) as stop:
            parser.parse_args(argv)
        assert stop.value.code == 2
        assert error in capsys.readouterr().err


def test_inherited_flag_values_use_the_offline_test_host():
    namespace = {}
    exec(_INHERITED_FLAG, namespace)
    with TestHost(namespace["plugin"]) as host:
        # TestHost takes the command path separately and already parses the whole lineage.
        for argv, enabled in (([], False), (["--json"], True), (["--json", "-j"], True)):
            _, args = ast.literal_eval(host.run_command("skill-layers list", argv))
            assert args == {"json": enabled, "verbose": False, "all": False}
        _, args = ast.literal_eval(host.run_command("skill-layers reports daily", ["-j"]))
        assert args == {"json": True, "verbose": False}


@pytest.mark.parametrize("name, kwargs, message", [
    ("format", {}, "inherited"),
    ("--format", {}, "inherited"),
    ("--format", {"flag": True, "negatable": True}, "inherited"),
    ("--format", {"flag": True, "required": True}, "inherited"),
    ("--format", {"flag": True, "exclusive_group": "output"}, "inherited"),
    ("--format", {"flag": True, "choices": ("json",)}, "Flags cannot declare values"),
    ("--format", {"flag": True, "default": False}, "Flags cannot declare values"),
    ("--format", {"flag": True, "kind": int}, "Flags cannot declare values"),
    ("--format", {"flag": True, "repeat": True}, "cannot be repeated"),
    ("--format", {"flag": True, "one_or_more": True}, "cannot combine"),
    ("--format", {"flag": True, "optional": True}, "only on a positional"),
    ("-p", {"flag": True}, "Hermes reads -p"),
    ("--profile", {"flag": True}, "Hermes reads --profile"),
    ("--format", {"flag": True, "aliases": ("--resume",)}, "Hermes reads --resume"),
])
def test_invalid_inherited_flag_declarations_are_refused(name, kwargs, message):
    with pytest.raises(ValueError, match=message):
        CliArgument(name, inherited=True, **kwargs)


def test_inherited_must_be_boolean():
    with pytest.raises(TypeError, match="inherited must be a boolean"):
        CliArgument("--format", flag=True, inherited=1)


@pytest.mark.parametrize("argv, message", [
    (("desk", "approve", "123"), "--scope"),
    (("desk", "-s", "test", "resolve", "c1", "--path", "x", "--take", "local"), "--revision"),
    (("desk", "-s", "test", "resolve", "c1", "--revision", "1", "--path", "x"), "one of the arguments"),
    (("desk", "-s", "test", "fix", "c1", "--revision", "1", "--path", "x", "--take", "local", "-f", "x"),
     "not allowed with argument"),
    (("desk", "-s", "test", "resolve", "c1", "--revision", "1", "--path", "x", "--take", "other"),
     "invalid choice"),
    (("desk", "-s", "test", "reporting", "configure", "--profiles"), "expected at least one argument"),
    (("desk", "-s", "test", "reporting", "configure", "--profiles", "a", "other"), "invalid choice"),
    (("desk", "-s", "test", "approve"), "required: code"),
    (("desk", "-s", "test", "confirm"), "required: --confirmed"),
])
def test_invalid_declared_arguments_stop_at_the_cli_parser(activate, monkeypatch, capsys, argv, message):
    activate(desk=_ARGUMENTS)
    monkeypatch.setattr(sys, "argv", ["hermes", *argv])
    parser, _ = main._build_cli_parser()
    capsys.readouterr()
    with pytest.raises(SystemExit) as stop:
        parser.parse_args(argv)
    assert stop.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert message in captured.err


@pytest.mark.parametrize("name, kwargs, message", [
    ("path", {"required": True}, "only on an option"),
    ("--path", {"required": True, "default": "x"}, "cannot declare a default"),
    ("path", {"exclusive_group": "input"}, "only on an option"),
    ("--path", {"exclusive_group": ""}, "group name"),
    ("--path", {"exclusive_group": "input", "required": True}, "individually required"),
    ("--path", {"exclusive_group": "input", "default": "x"}, "cannot declare a default"),
    ("--paths", {"one_or_more": True, "repeat": True}, "cannot combine"),
    ("--paths", {"one_or_more": True, "flag": True}, "cannot combine"),
    ("paths", {"one_or_more": True, "optional": True}, "cannot combine"),
    ("--paths", {"one_or_more": True, "default": ()}, "nonempty tuple"),
    ("--paths", {"one_or_more": True, "default": ("z",), "choices": ("x",)}, "in choices"),
])
def test_invalid_argument_declarations_are_refused(name, kwargs, message):
    with pytest.raises(ValueError, match=message):
        CliArgument(name, **kwargs)


def test_exclusive_group_must_have_at_least_two_options_on_the_same_command():
    plugin = Plugin()
    with pytest.raises(ValueError, match="at least two options"):
        plugin.cli_command("desk", arguments=(CliArgument("--file", exclusive_group="input"),))(
            lambda ctx, args: None
        )


_PARENT_VARIADIC = """
from hermes_sdk import CliArgument, Plugin

plugin = Plugin()

def show(ctx, args):
    return repr(args)

def parent(**kwargs):
    plugin.cli_command('desk', arguments=(CliArgument('--profiles', **kwargs),))(show)

def child():
    plugin.cli_command('desk pick', aliases=('choose',), arguments=(
        CliArgument('item'), CliArgument('--limit', kind=int, required=True, aliases=('-l',)),
    ))(show)

if parent_first:
    parent(one_or_more=True)
else:
    child()

before = plugin.extensions
try:
    if parent_first:
        child()
    else:
        parent(one_or_more=True)
except ValueError as exc:
    assert "desk: --profiles uses one_or_more, which is only supported on leaf commands" == str(exc)
else:
    raise AssertionError('a parent command accepted one_or_more')

assert plugin.extensions == before
if not parent_first:
    parent(repeat=True)
"""


@pytest.mark.parametrize("parent_first", [True, False], ids=["parent-first", "child-first"])
def test_parent_variadic_is_rejected_before_reaching_the_cli(activate, monkeypatch, capsys, parent_first):
    activate(desk=f"parent_first = {parent_first!r}\n{_PARENT_VARIADIC}")
    if parent_first:
        assert ast.literal_eval(_run(capsys, monkeypatch, "desk", "--profiles", "a", "b")) == {
            "profiles": ("a", "b"),
        }
    else:
        assert ast.literal_eval(_run(
            capsys, monkeypatch, "desk", "--profiles", "a", "--profiles", "b", "choose", "widget", "-l", "3",
        )) == {"profiles": ("a", "b"), "item": "widget", "limit": 3}


@pytest.mark.parametrize("parent_first", [True, False], ids=["parent-first", "child-first"])
def test_parent_variadic_is_rejected_before_reaching_test_host(parent_first):
    namespace = {"parent_first": parent_first}
    exec(_PARENT_VARIADIC, namespace)
    with TestHost(namespace["plugin"]) as host:
        if parent_first:
            assert ast.literal_eval(host.run_command("desk", ["--profiles", "a", "b"])) == {
                "profiles": ("a", "b"),
            }
        else:
            assert ast.literal_eval(host.run_command(
                "desk pick", ["--profiles", "a", "--profiles", "b", "widget", "-l", "3"],
            )) == {"profiles": ("a", "b"), "item": "widget", "limit": 3}


def test_offline_test_host_parses_the_declared_arguments():
    plugin = Plugin()
    plugin.cli_command("desk", arguments=(
        CliArgument("--scope", required=True, aliases=("-s",)),
        CliArgument("--take", exclusive_group="input"),
        CliArgument("--file", exclusive_group="input"),
        CliArgument("codes", one_or_more=True, kind=int),
    ))(lambda ctx, args: args)
    with TestHost(plugin) as host:
        assert host.run_command("desk", ["-s", "test", "--take", "source", "1", "2"]) == {
            "scope": "test", "take": "source", "file": None, "codes": (1, 2),
        }
        with pytest.raises((SystemExit, argparse.ArgumentError)):
            host.run_command("desk", ["-s", "test", "1"])


# ``logs`` registers after plugin commands and ``status`` before them; ``pm`` never reaches the parser.
@pytest.mark.parametrize("taken", ["logs", "status", "chat", "help", "gui", "pm"])
def test_an_alias_never_takes_a_hermes_command(activate, monkeypatch, capsys, caplog, taken):
    manager = activate(desk=_commands(desk=(taken, "dsk"), extra=()))
    assert set(manager._cli_commands) == {"desk", "dsk", "extra"}
    assert f"skipped alias {taken} of hermes desk; the name belongs to Hermes" in caplog.text
    assert _run(capsys, monkeypatch, "desk") == _run(capsys, monkeypatch, "dsk") == "desk desk"
    assert _run(capsys, monkeypatch, "extra") == "desk extra"


@pytest.mark.parametrize("owner, borrower", [("aa", "zz"), ("zz", "aa")])
def test_a_plugins_own_command_beats_another_plugins_alias(activate, monkeypatch, capsys, caplog, owner, borrower):
    """Plugins load in name order, so this covers the alias coming second and coming first."""
    sources = {owner: _commands(reports=()), borrower: _commands(desk=("reports",))}
    manager = activate(**sources)
    assert _run(capsys, monkeypatch, "reports") == f"{owner} reports"
    assert _run(capsys, monkeypatch, "desk") == f"{borrower} desk"
    assert "reports" in caplog.text and f"plugin {borrower}" in caplog.text.lower()
    manager.unload(borrower)
    assert _run(capsys, monkeypatch, "reports") == f"{owner} reports"


def test_the_first_of_two_equal_aliases_stays(activate, monkeypatch, capsys, caplog):
    activate(aa=_commands(desk=("d",)), zz=_commands(door=("d",)))
    assert _run(capsys, monkeypatch, "d") == "aa desk"
    assert _run(capsys, monkeypatch, "door") == "zz door"
    assert "Plugin zz: skipped alias d of hermes door; the name belongs to plugin aa" in caplog.text


# ``made`` keeps the handles the test disposes, in the order the commands register.
_DIRECT = """
made = []
def register(ctx):
    def add(name, *aliases):
        def run(values, **others): return 'action ' + name, 0
        made.append(ctx.register_cli_action(name, [{'description': name, 'fields': [], 'path': (), 'handler': run,
                                                    'aliases': aliases}]))
    add('desk', 'd')
    add('taken')
    add('desk', 'taken', 'd')
    add('door', 'd')
    ctx.register_command('drop', lambda args: made[int(args)].dispose())
"""


def test_an_alias_never_takes_its_own_plugins_command(activate, monkeypatch, capsys, caplog):
    manager = activate(desk=_DIRECT)
    assert _run(capsys, monkeypatch, "taken") == "action taken"
    assert _run(capsys, monkeypatch, "d") == _run(capsys, monkeypatch, "desk") == "action desk"
    assert "skipped alias taken of hermes desk; the name belongs to this plugin's command taken" in caplog.text
    assert "skipped alias d of hermes door; the name belongs to this plugin's command desk" in caplog.text
    # Registering ``desk`` again replaced its alias, so that is no conflict.
    assert "skipped alias d of hermes desk" not in caplog.text
    manager.unload("desk")
    assert not manager._cli_commands


def test_disposing_a_command_releases_its_aliases(activate, monkeypatch, capsys):
    manager = activate(desk=_DIRECT)
    drop = manager._plugin_commands["drop"]["handler"]
    drop("2")  # back to the first registration of ``desk``
    assert _run(capsys, monkeypatch, "d") == _run(capsys, monkeypatch, "desk") == "action desk"
    drop("0")
    drop("0")
    assert set(manager._cli_commands) == {"taken", "door"}
    assert not [r for r in manager._ownership_ledger["desk"] if r.kind == "cli_command" and r.key in {"desk", "d"}]
    manager.unload("desk")
    assert not manager._cli_commands


@pytest.mark.parametrize("alias", ["-h", "-p", "-c", "-r", "--help", "--profile", "--continue", "--resume"])
def test_an_option_alias_cannot_be_one_hermes_reads_first(alias):
    with pytest.raises(ValueError, match=f"Hermes reads {alias} itself"):
        CliArgument("--account", aliases=(alias,))


_OLDER = """
def run(values, *, cli_echo, cli_wait, cli_choose, cli_checklist, cli_ask, cli_confirm, cli_model):
    cli_echo('told')
    return 'ok', 0
def register(ctx):
    ctx.register_cli_action('desk', [{'description': 'Desk', 'fields': [], 'path': (), 'handler': run}])
"""
_NEWER = """
def run(values, *, cli_interactive, cli_read_input, **others): return f'{cli_interactive} {cli_read_input(False, 9)}', 0
def register(ctx):
    ctx.register_cli_action('desk', [{'description': 'Desk', 'fields': [], 'path': (), 'handler': run,
                                      'terminal': True}])
"""


def test_a_handler_gets_the_new_keywords_only_when_it_asks(activate, monkeypatch, capsys):
    activate(desk=_OLDER)
    assert _run(capsys, monkeypatch, "desk") == "told\nok"
    monkeypatch.setattr(sys, "stdin", io.StringIO("piped"))
    activate(desk=_NEWER)
    assert _run(capsys, monkeypatch, "desk") == "False piped"


# Its own process: a real SIGINT, and a clean exit shows no thread still holds standard input.
_WAITING = """
import argparse, sys
from hermes_cli.plugin_sdk import cli

def handler(values, *, cli_read_input, cli_ask, **others):
    first = cli_ask('', '', False) if 'ask' in sys.argv else None
    read = sys.stdin.read
    def announced(size):
        print('reading', flush=True)
        return read(size)
    sys.stdin.read = announced
    text = cli_read_input(False, 1048576)
    print('ended', flush=True)
    return repr((first, text, sys.stdin.readline() if 'ask' in sys.argv else None)), 0

cli.run_action(argparse.Namespace(_plugin_arguments=(), _plugin_action=handler))
"""


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("sent, argv, expected", [
    (b"", (), "(None, '', None)"), (b"partial \xc3", (), "(None, '', None)"),
    (b"yes\nkept", ("ask",), "('yes', '', 'after\\n')")])
def test_ctrl_c_ends_a_read_of_a_pipe_still_open(tmp_path, sent, argv, expected):
    env = {**os.environ, "HERMES_HOME": str(tmp_path)}
    with subprocess.Popen([sys.executable, "-c", _WAITING, *argv], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env=env) as child:
        assert child.stdin and child.stdout and child.stderr
        watchdog = threading.Timer(30, child.kill)  # a read that never ends fails here instead of hanging
        watchdog.daemon = True
        watchdog.start()
        child.stdin.write(sent)
        child.stdin.flush()
        while b"reading" not in (line := child.stdout.readline()):
            assert line, child.stderr.read()
        child.send_signal(signal.SIGINT)
        # The writer is still open: only Ctrl-C can have ended the read.
        assert child.stdout.readline() == b"ended\n"
        if argv:  # the same pipe serves the next read
            child.stdin.write(b"after\n")
            child.stdin.flush()
        shown = child.stdout.readline().decode().strip()
        assert child.wait(timeout=60) == 0, child.stderr.read()
        watchdog.cancel()
        assert shown == expected


@pytest.mark.platforms("posix")
def test_a_pipe_is_read_whole_and_left_in_place(monkeypatch):
    read_end, write_end = os.pipe()
    text = "é" * (MAX_READ_BYTES // 2)

    def feed() -> None:
        with open(write_end, "wb") as pipe:
            pipe.write(text.encode())

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    with open(read_end, encoding="utf-8") as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        before = os.fstat(read_end)
        assert read_input(False, MAX_READ_BYTES, threading.Event()) == text
        after = os.fstat(read_end)
        assert (before.st_dev, before.st_ino) == (after.st_dev, after.st_ino)
    writer.join(timeout=30)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("sent", ["x" * 11, "é" * 6, "x" * 9 + "é", "😀" * 3])
def test_too_much_input_is_refused_while_the_writer_waits(monkeypatch, sent):
    read_end, write_end = os.pipe()
    os.write(write_end, sent.encode())
    with open(read_end, encoding="utf-8") as stdin, ThreadPoolExecutor(1) as pool:
        monkeypatch.setattr(sys, "stdin", stdin)
        reading = pool.submit(read_input, False, 10, threading.Event())
        try:
            with pytest.raises(ValueError, match="longer than 10 bytes"):
                reading.result(timeout=10)
        finally:
            os.close(write_end)  # ends a read that is still waiting


@pytest.mark.parametrize("text", ["x" * 10, "é" * 5, "😀😀é", "a\n" * 5])
def test_input_of_exactly_the_limit_is_read_whole(monkeypatch, text):
    limit = len(text.encode())
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    assert read_input(False, limit, threading.Event()) == text
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    with pytest.raises(ValueError, match=f"longer than {limit - 1} bytes"):
        read_input(False, limit - 1, threading.Event())


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("sent", [b"partial", b"partial \xc3"])
def test_input_cut_short_by_an_error_is_not_returned(monkeypatch, sent):
    listener = socket.create_server(("127.0.0.1", 0))
    with listener, socket.create_connection(listener.getsockname()) as reader:
        writer, _ = listener.accept()
        with open(reader.fileno(), encoding="utf-8", closefd=False) as stdin, ThreadPoolExecutor(1) as pool:
            read = stdin.read
            started = threading.Event()

            def announced(size: int) -> str:
                started.set()
                return read(size)

            monkeypatch.setattr(stdin, "read", announced)
            monkeypatch.setattr(sys, "stdin", stdin)
            before = os.fstat(reader.fileno())
            reading = pool.submit(read_input, False, 100, threading.Event())
            assert started.wait(30)
            writer.sendall(sent)
            # Closing with no linger resets the connection.
            writer.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            writer.close()
            with pytest.raises(ConnectionResetError):
                reading.result(timeout=30)
            after = os.fstat(reader.fileno())
            assert (before.st_dev, before.st_ino) == (after.st_dev, after.st_ino)


@pytest.mark.platforms("posix")
def test_a_read_that_finds_nothing_yet_is_tried_again(monkeypatch):
    """Another process sharing a non-blocking pipe can take the bytes ``select`` announced."""
    read_end, write_end = os.pipe()
    read, refused = os.read, []

    def first_refused(fd: int, size: int) -> bytes:
        if not refused:
            refused.append(fd)
            raise BlockingIOError
        return read(fd, size)

    monkeypatch.setattr(os, "read", first_refused)
    os.write(write_end, b"whole")
    os.close(write_end)
    with open(read_end, encoding="utf-8") as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        assert read_input(False, 100, threading.Event()) == "whole" and refused


@pytest.mark.parametrize("limit", [0, -1, MAX_READ_BYTES + 1, True, 1.5])
def test_the_calling_process_bounds_the_read_itself(monkeypatch, limit):
    monkeypatch.setattr(sys, "stdin", io.StringIO("abc"))
    with pytest.raises(ValueError, match="max_bytes must be between 1 and 1048576"):
        read_input(False, limit, threading.Event())
    assert read_input(False, MAX_READ_BYTES, threading.Event()) == "abc"


def test_a_plugin_sees_the_bound_as_a_value_error(activate, monkeypatch, capsys):
    activate(desk="""
from hermes_sdk import Plugin
plugin = Plugin()
@plugin.cli_command('desk')
def desk(ctx, args):
    try:
        return ctx.ui.read_input(max_bytes=1048577)
    except ValueError as exc:
        return str(exc)
""")
    monkeypatch.setattr(sys, "stdin", io.StringIO("abc"))
    assert _run(capsys, monkeypatch, "desk") == "max_bytes must be between 1 and 1048576"
