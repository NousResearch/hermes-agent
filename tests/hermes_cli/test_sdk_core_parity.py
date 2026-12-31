"""Core parity services and declarations through real plugin loading, in-process and in the plugin host."""

import argparse
import json
import os
from types import SimpleNamespace

import pytest

from agent import terminal_env_registry
from hermes_cli import curses_ui, plugin_events, plugins, process_identity
from hermes_cli.main import _attach_plugin_cli_command
from hermes_cli.plugin_sdk.policy import HostPolicy
from hermes_cli.plugin_validate import validate_plugin_dir
from tools.calls import handle_function_call
from tools.context import set_interrupt
from tools.registry import registry

_SOURCE = """
import json, os
from hermes_sdk import CliArgument, CliUI, Plugin, ToolCall
from hermes_sdk.providers import ImageGenProvider, interrupted
from hermes_sdk.services import Choice
from hermes_sdk.terminal import TerminalEnvironmentProvider

plugin = Plugin()

class Painter(ImageGenProvider):
    name = 'painter'
    def generate(self, prompt, **kwargs):
        return {'success': True, 'stopped': interrupted(), 'pid': os.getpid()}

class Box(TerminalEnvironmentProvider):
    name = 'soundbox'
    def is_available(self):
        return True
    def create_environment(self, **kwargs):
        raise NotImplementedError
    def post_setup(self, ui=None):
        assert isinstance(ui, CliUI)
        room = ui.choose('Room', [Choice('a', 'A'), Choice('b', 'B')], description='Pick one', searchable=True)
        assert ui.ask('Name') == 'typed'
        plugin_services.settings.set('room', room)

class Old(TerminalEnvironmentProvider):
    name = 'oldbox'
    def is_available(self):
        return True
    def create_environment(self, **kwargs):
        raise NotImplementedError
    def post_setup(self):
        plugin_services.settings.set('old', True)

plugin.provider(Painter())
plugin.provider(Box())
plugin.provider(Old())

@plugin.setup
def setup(ctx):
    global plugin_services
    plugin_services = ctx.services

def one(info):
    return 'one ' + info.session_id
def required(info, svc):
    return 'required ' + svc.profile
def keyword(info, *, services):
    return 'keyword ' + services.profile
def unrelated(info, limit=3):
    return f'unrelated {limit}'
def later(info, limit=3, services=None):
    return f'later {limit} {services.profile}'
def extra(info, **kwargs):
    return f'extra {kwargs}'
def first(services):
    return 'first ' + services.session_id
def bare(info, services=None, /):
    return 'bare ' + services.profile
def spaced(info, limit=3, services=None, /):
    return f'spaced {limit} {services.profile}'
for fn in (one, required, keyword, unrelated, later, extra, first, bare, spaced):
    plugin.system_prompt_section(fn.__name__, fn)
plugin.system_prompt_section('builtin', str)

@plugin.tool(toolset='soundcheck', default_platforms=('feishu',))
def probe(ctx: ToolCall, what: str, arg: str = ''):
    \"\"\"Read one service.\"\"\"
    s = ctx.services
    if what == 'call':
        return [ctx.conversation_id, ctx.user_task, os.getpid()]
    if what == 'dirs':
        return [str(s.legacy_data_dir), str(s.data_dir)]
    if what == 'memory':
        return s.curated_memory(arg)
    if what == 'value':
        return s.redaction.redact_value(json.loads(arg))
    if what == 'proxy':
        return [s.redaction.proxy_error(OSError(arg), 'https://api.example.com/x'),
                s.redaction.proxy_error(arg, 'http://bob:hunter2@proxy.example.com:8080')]
    if what == 'proxy_urls':
        text, urls, proxy = json.loads(arg)
        return s.redaction.proxy_error(OSError(text), *urls, proxy=proxy)
    if what == 'paths':
        paths = s.policy.protected_paths(arg or None)
        assert type(paths) is tuple
        return list(paths)
    if what == 'platforms':
        return list(s.policy.connected_platforms())
    if what == 'here':
        return s.policy.check_runs_here()
    if what == 'role':
        return s.process_role
    if what == 'emit':
        try:
            return s.events.emit(arg, {'n': (1, 2)})
        except ValueError as exc:
            return 'refused: ' + str(exc)

@plugin.cli_command('soundcheck', arguments=(
    CliArgument('-y', flag=True), CliArgument('-n', kind=int, default=1), CliArgument('action')))
def cli(ctx, args):
    if args['action'] == 'model':
        return ctx.ui.prompt_model(['m1', 'm2'], current='m2', provider='acme')
    return json.dumps(dict(args))

@plugin.cli_command('zap', arguments=(CliArgument('-z'),))
def zap(ctx, args):
    return json.dumps(dict(args))

@plugin.cli_command('zapflag', arguments=(CliArgument('-z', flag=True),))
def zapflag(ctx, args):
    return json.dumps(dict(args))
"""


@pytest.fixture(params=["in_process", "host"])
def loaded(tmp_path, monkeypatch, request):
    folder = tmp_path / "plugins" / "soundcheck"
    folder.mkdir(parents=True)
    (tmp_path / "empty").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(tmp_path / "empty"))
    (tmp_path / "config.yaml").write_text(
        f"plugins:\n  enabled: [soundcheck]\n  isolation: {request.param}\n")
    (folder / "plugin.yaml").write_text(
        "name: soundcheck\nversion: 1.0.0\ndescription: Check audio\nprovides_tools: [probe]\n")
    (folder / "__init__.py").write_text(_SOURCE)
    report = validate_plugin_dir(folder)
    assert report.ok, [check for check in report.checks if not check[1]]
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    assert not manager.failed_loads()
    pid = os.getpid() if request.param == "in_process" else manager._plugin_host().info["pid"]

    def probe(what: str, arg: str = "", **ids):
        answer = handle_function_call("probe", {"what": what, "arg": arg}, **ids)
        try:
            return json.loads(answer)
        except ValueError:
            return answer

    yield SimpleNamespace(home=tmp_path, manager=manager, pid=pid, probe=probe)
    manager.unload()


def test_tool_call_metadata_and_default_platforms(loaded):
    assert loaded.probe("call", session_id="s2", conversation_id="s1", user_task="ship it") == ["s1", "ship it", loaded.pid]
    assert loaded.probe("call")[:2] == [None, None]
    entry = registry.get_entry("probe", scope=loaded.manager.scope_key)
    assert entry.default_platforms == frozenset({"feishu"})


def test_legacy_directory_is_the_one_ctx_state_used(loaded):
    legacy, current = loaded.probe("dirs")
    from hermes_cli.plugins_state import PluginState

    assert legacy == str(PluginState("soundcheck").data_dir) and "agent-plugin-soundcheck-" in legacy
    assert current == str(loaded.home / "plugin-data" / "soundcheck")


def test_curated_memory_is_read_and_never_created(loaded):
    assert loaded.probe("memory", "user") == ""
    assert not (loaded.home / "memories" / "USER.md").exists()
    (loaded.home / "memories").mkdir(exist_ok=True)
    (loaded.home / "memories" / "USER.md").write_text("Likes tea", encoding="utf-8")
    (loaded.home / "memories" / "MEMORY.md").write_text("Uses zsh", encoding="utf-8")
    assert [loaded.probe("memory", target) for target in ("user", "memory")] == ["Likes tea", "Uses zsh"]
    assert "Unknown curated memory" in json.dumps(loaded.probe("memory", "../SOUL"))


def test_structured_redaction_stays_forced(loaded, monkeypatch):
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    value = {"api_key": "opaque-credential-value", "count": 3, "ok": None,
             "rows": ["plain", "https://bob:hunter2secret@example.com/x"]}
    masked = loaded.probe("value", json.dumps(value))
    assert masked["count"] == 3 and masked["ok"] is None and masked["rows"][0] == "plain"
    assert "opaque-credential-value" not in json.dumps(masked) and "hunter2secret" not in json.dumps(masked)


@pytest.mark.parametrize("keys", [
    ["https://example.com/hook?token=secret1111", "https://example.com/hook?token=secret2222"],
    ["https://bob:hunter2one@example.com/x", "https://bob:hunter2two@example.com/x"],
    ["sk-proj-" + "A" * 30 + "wxyz", "sk-proj-" + "B" * 30 + "wxyz"],
])
@pytest.mark.parametrize("reverse", [False, True])
def test_masked_keys_that_become_equal_all_survive(loaded, monkeypatch, keys, reverse):
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    keys = keys[::-1] if reverse else keys
    [single] = loaded.probe("value", json.dumps({keys[0]: 0}))
    assert single != keys[0]
    assert loaded.probe("value", json.dumps({keys[0]: 0, keys[1]: 1})) == {single: 0, f"{single} (2)": 1}
    # The caller's own keys, one already masked and one already numbered, keep their names and values.
    value = {keys[0]: 0, keys[1]: 1, single: 2, f"{single} (2)": 3}
    masked = loaded.probe("value", json.dumps({"map": value}))["map"]
    assert list(masked.values()) == [0, 1, 2, 3] and (masked[single], masked[f"{single} (2)"]) == (2, 3)
    assert all(name.startswith(single) and set(name.removeprefix(single)) <= set(" (0123456789)") for name in masked)


def test_proxy_errors_never_repeat_the_proxy_credential(loaded, monkeypatch):
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    text = "Invalid port: 'hunter2'"
    ambient, chosen = loaded.probe("proxy", text)
    assert ambient == text  # no proxy carried it, so the reason stays readable
    assert chosen == "ProxyError via http://proxy.example.com:8080"
    monkeypatch.setenv("HTTPS_PROXY", "http://bob:hunter2@corp.example.com:3128")
    assert loaded.probe("proxy", text)[0] == "OSError via http://corp.example.com:3128"


def test_proxy_errors_tell_a_proxy_from_a_target(loaded, monkeypatch):
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)

    def shown(text, *urls, proxy=None):
        return loaded.probe("proxy_urls", json.dumps([text, urls, proxy]))

    target = "https://api.example.com/users/alice@example.com"
    hidden = "OSError via <unparseable URL redacted>"
    reason = "Connection refused"
    assert shown(reason, target) == shown(reason, target, proxy="http://proxy:8080") == reason
    assert shown("Invalid port: 'hunter2'", target, proxy="http://user:hunter2") == hidden
    assert shown("Invalid proxy http://proxy:8080/hunter2", target, proxy="http://proxy:8080/hunter2") == \
        "OSError via http://proxy:8080"
    assert shown("407 for bob", target, "http://bob:***@proxy.example.com:8080") == "OSError via http://proxy.example.com:8080"
    # Unlabelled proxies whose password ends the authority early, or that have no scheme.
    for proxy in ("http://user:hunter2", "http://bob:hun/ter2@proxy:8080", "http://bob:12/ter2@proxy:8080",
                  "http://bob:#ter2@proxy:8080", "http://bob:?ter2@proxy", "bob:ter2@proxy:8080", "http://[bob:ter2"):
        assert shown("Invalid proxy ter2", target, proxy) == hidden, proxy


def test_protected_paths_cover_every_store_the_write_guard_denies(loaded):
    from agent.file_safety import get_write_denied_error
    from hermes_cli.home_data_layout import HERMES_PROTECTED_SUBPATHS

    root, profile = loaded.home, loaded.home / "profiles" / "work"
    profile.mkdir(parents=True)
    for paths in (loaded.probe("paths"), loaded.probe("paths", os.path.expanduser("~"))):
        for home in (root, profile):
            for sub in HERMES_PROTECTED_SUBPATHS:
                store = os.path.realpath(home.joinpath(*sub.split("/")))
                assert get_write_denied_error(store) and (store if sub == "state.db" else store + os.sep) in paths
            for free in ("auth.json", "config.yaml"):
                assert not any(str(home / free).startswith(path) for path in paths)
        assert all(get_write_denied_error(path + "x" if path.endswith(os.sep) else path) for path in paths)


def test_protected_paths_match_the_write_guard(loaded):
    from agent.file_safety import get_write_denied_error

    home = loaded.home / "someone"
    paths = loaded.probe("paths", str(home))
    assert paths == sorted(paths)
    assert {str(home / ".ssh" / "id_rsa"), str(home / ".aws") + os.sep, str(loaded.home / ".env")} <= set(paths)
    default = loaded.probe("paths")
    assert all(get_write_denied_error(path + "x" if path.endswith(os.sep) else path) for path in default)


def test_connected_platforms_are_this_profiles_live_ones(loaded, monkeypatch):
    from gateway import status

    assert loaded.probe("platforms") == []
    rows = {"telegram": "connected", "discord": "retrying", "slack": "connected", "work:matrix": "connected"}
    (loaded.home / "gateway_state.json").write_text(json.dumps({"platforms": {k: {"state": v} for k, v in rows.items()}}))
    monkeypatch.setattr(status, "multiplexer_liveness_for_profile", lambda home: None)
    assert loaded.probe("platforms") == []  # a record without a live gateway proves nothing
    monkeypatch.setattr(status, "resolve_gateway_liveness",
                        lambda **_: SimpleNamespace(running=True, pid=os.getpid(), source="pid", runtime=None))
    assert loaded.probe("platforms") == ["slack", "telegram"]


def test_connected_platforms_of_a_served_profile(loaded, monkeypatch):
    from gateway import status

    record = {"platforms": {"telegram": {"state": "connected"}, "work:matrix": {"state": "connected"}}}
    monkeypatch.setattr(status, "resolve_gateway_liveness",
                        lambda **_: SimpleNamespace(running=True, pid=7, source="multiplexer", runtime=record))
    monkeypatch.setattr(status, "multiplexer_liveness_for_profile", lambda home: (7, record))
    monkeypatch.setattr(status, "profile_name_for_home", lambda home: "work")
    assert loaded.probe("platforms") == ["matrix"]


def test_a_plugin_learns_that_its_profile_runs_elsewhere(loaded, monkeypatch, tmp_path_factory):
    from hermes_cli import profiles_run_elsewhere as elsewhere

    assert loaded.probe("here") is None
    elsewhere.mark_profile_run_elsewhere("default", "sandbox-plugin")
    assert loaded.probe("here") == elsewhere.run_elsewhere_refusal(loaded.home)
    assert "'sandbox-plugin'" in loaded.probe("here")
    # The answer is about the plugin's own profile, whichever home the calling thread is on.
    policy = HostPolicy(lambda: loaded.home)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path_factory.mktemp("other")))
    assert elsewhere.run_elsewhere_refusal() is None and "'sandbox-plugin'" in (policy.check_runs_here() or "")
    elsewhere.clear_profile_run_elsewhere("default", "sandbox-plugin", root=loaded.home)
    assert policy.check_runs_here() is None


def test_process_role_of_a_backend(loaded, monkeypatch):
    for name in ("HERMES_KANBAN_TASK", "_HERMES_GATEWAY", "HERMES_GATEWAY_SESSION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(process_identity, "_serve_backend", False)
    assert loaded.probe("role") == "cli"
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    assert loaded.probe("role") == "tui"
    process_identity.mark_serve_backend()
    assert loaded.probe("role") == "serve"
    monkeypatch.setenv("_HERMES_GATEWAY", "1")
    assert loaded.probe("role") == "gateway"
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t1")
    assert loaded.probe("role") == "worker"


def test_backend_startup_takes_the_serve_role_before_plugins_load(monkeypatch):
    from hermes_cli.main_dashboard import _resolve_dashboard_web_dist

    monkeypatch.setenv("HERMES_SERVE_HEADLESS", "")
    monkeypatch.setattr(process_identity, "_serve_backend", False)
    _resolve_dashboard_web_dist(SimpleNamespace(), True)
    assert process_identity.is_serve_backend()


def test_events_go_out_under_the_plugins_own_id(loaded, monkeypatch):
    from tui_gateway import server

    sent = []
    monkeypatch.setattr(server, "_broadcast_global_event", lambda name, payload: sent.append((name, payload)))
    assert loaded.probe("emit", "track.done") is True
    assert sent == [("plugin.soundcheck.track.done", {"n": [1, 2]})]
    assert "refused" in loaded.probe("emit", "other/plugin")
    assert len(sent) == 1
    assert plugin_events.plugin_event_name("soundcheck", "track.done") == sent[0][0]


def test_provider_sees_the_callers_interrupt(loaded):
    from agent.image_gen_registry import get_provider

    painter = get_provider("painter")
    assert painter.generate("x") == {"success": True, "stopped": False, "pid": loaded.pid}
    set_interrupt(True)
    try:
        assert painter.generate("x")["stopped"] is True
    finally:
        set_interrupt(False)


def test_prompt_sections_receive_services_only_when_they_ask(loaded):
    sections = loaded.manager._system_prompt_sections
    text = {key: section.content({"session_id": "s1"}) for key, section in sections.items()}
    assert text.pop("builtin").startswith("PromptSession(session_id='s1'")  # no signature to read
    assert text == {"one": "one s1", "required": "required default", "keyword": "keyword default",
                    "unrelated": "unrelated 3", "later": "later 3 default", "extra": "extra {}", "first": "first s1",
                    "bare": "bare default", "spaced": "spaced 3 default"}


def test_terminal_setup_gets_this_terminals_pickers(loaded, monkeypatch):
    from hermes_cli import cli_output
    from hermes_cli.config import read_user_config_raw
    from hermes_cli.setup_terminal import _setup_backend_plugin

    seen = []

    def radiolist(title, items, selected=0, **options):
        seen.append((title, items, options["description"], options["searchable"]))
        return 1

    warnings = []
    monkeypatch.setattr(curses_ui, "curses_radiolist", radiolist)
    monkeypatch.setattr(cli_output, "line_input", lambda prompt: "typed")
    monkeypatch.setattr("hermes_cli.setup.print_warning", warnings.append)
    assert terminal_env_registry.get_provider("soundbox") is not None
    _setup_backend_plugin({}, "soundbox")
    _setup_backend_plugin({}, "oldbox")
    assert warnings == [] and seen == [("Room", ["A", "B"], "Pick one", True)]
    settings = read_user_config_raw()["plugins"]["entries"]["soundcheck"]["settings"]
    assert settings == {"room": "b", "old": True}


def test_cli_short_options_and_model_provider(loaded, monkeypatch, capsys):
    from hermes_cli import auth_model_picker, models_pricing

    picked = {}

    def pick(models, **options):
        picked.update(options)
        return models[0]

    monkeypatch.setattr(auth_model_picker, "prompt_model_selection", pick)
    monkeypatch.setattr(models_pricing, "get_pricing_for_provider", lambda provider: {"m1": {"prompt": provider}})
    parser = argparse.ArgumentParser()
    _attach_plugin_cli_command(parser.add_subparsers(dest="command"), loaded.manager._cli_commands["soundcheck"])
    for argv in (["soundcheck", "-y", "-n", "4", "show"], ["soundcheck", "model"]):
        parsed = parser.parse_args(argv)
        parsed.func(parsed)
    shown, model = capsys.readouterr().out.splitlines()
    assert json.loads(shown) == {"y": True, "n": 4, "action": "show"} and model == "m1"
    assert picked == {"current_model": "m2", "title": "Select model:", "pricing": {"m1": {"prompt": "acme"}},
                      "confirm_provider": "acme"}


@pytest.mark.parametrize("argv, value", [
    (["zap", "-z", "hello"], "hello"), (["zapflag", "-z"], True), (["-m", "foo", "zap", "-z", "hello"], "hello")])
def test_plugin_command_keeps_its_z_option_on_termux(loaded, monkeypatch, capsys, argv, value):
    from hermes_cli import main

    monkeypatch.setenv("TERMUX_VERSION", "0.118")
    monkeypatch.delenv("HERMES_TERMUX_DISABLE_FAST_CLI", raising=False)
    monkeypatch.setattr("sys.argv", ["hermes", *argv])
    try:
        main.main()
    except SystemExit as stop:
        assert not stop.code
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"z": value}


def test_turn_end_event_names_the_compression_root(monkeypatch):
    from agent.turn_observer_lifecycle import mark_turn_started, observe_turn_completion

    events = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda name, **payload: events.append(payload))
    agent = SimpleNamespace(session_id="s2", _inherited_conversation_id="s1")
    with observe_turn_completion(agent):
        mark_turn_started(agent, session_id="s2", task_id="t", turn_id="u", model="m", platform="cli")
    assert events[0]["conversation_id"] == "s1"

    from cli import _invoke_interrupted_session_end

    _invoke_interrupted_session_end(agent, "s2", "shutdown")
    assert events[1]["conversation_id"] == "s1"
