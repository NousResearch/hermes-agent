"""``hermes computer-use screen`` runs in its own process, where nothing else has loaded the plugins: it must load
them itself, or a profile served by a Bot Screen provider is answered for (and started on) core's own desktop."""

import argparse
import json

import pytest

import hermes_yaml as yaml
from bots.desktop import runtime, screen_registry
from hermes_cli.subcommands.computer_use_screen import build_screen_parser
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

# One plugin that supplies both the computer_use driver and the screen, laid out as the developer guide says.
_PLUGIN = '''
from pathlib import Path
from bots.desktop.screen_provider import BotScreenProvider
from tools.computer_use.backend import ComputerUseProvider

STATE = Path(__file__).with_name("calls.txt")

def _log(call):
    with STATE.open("a") as fh:
        print(call, file=fh)

class Driver(ComputerUseProvider):
    name = "both"
    def create_backend(self, *, permission_mode): raise NotImplementedError

class Screen(BotScreenProvider):
    name = "both"
    def serves(self, profile_key): return True
    def status(self, profile_key): return {"running": True, "display": "Plugin desk"}
    def start(self, *, wait_seconds): _log("start")
    def stop(self):
        _log("stop")
        return True
    def socket_path(self): return None

def register(ctx):
    if hasattr(ctx, "register_computer_use_provider"):
        ctx.register_computer_use_provider(Driver())
    if hasattr(ctx, "register_screen_provider"):
        ctx.register_screen_provider(Screen())
'''


@pytest.fixture
def plugin_dir(tmp_path):
    home = tmp_path / "home"
    folder = home / "plugins" / "both"
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text(yaml.safe_dump(
        {"name": "both", "version": "1.0.0", "description": "driver and screen", "kind": "standalone"}))
    (folder / "__init__.py").write_text(_PLUGIN)
    (home / "config.yaml").write_text(yaml.safe_dump(
        {"plugins": {"enabled": ["both"]}, "computer_use": {"backend": "both"}}))
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    token = set_hermes_home_override(str(home))
    yield folder
    reset_hermes_home_override(token)
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]


def _run(*argv):
    parser = argparse.ArgumentParser()
    build_screen_parser(parser.add_subparsers(),
                        lambda sub, help_text: sub.add_argument("--json", action="store_true"))
    args = parser.parse_args(["screen", *argv])
    return args.screen_func(args)


def test_the_cli_reports_starts_and_stops_the_providers_screen(plugin_dir, monkeypatch, capsys):
    def core(*_args, **_kwargs):
        raise AssertionError("core's own desktop was used for a profile a provider serves")

    monkeypatch.setattr(runtime, "_core_status", core)
    monkeypatch.setattr(runtime, "is_supported_host", core)

    assert _run("status", "--json") == 0
    assert json.loads(capsys.readouterr().out)["display"] == "Plugin desk"
    assert _run("start") == 0
    assert _run("stop") == 0
    assert (plugin_dir / "calls.txt").read_text().split() == ["start", "stop"]


def test_one_standalone_plugin_supplies_the_driver_and_the_screen(plugin_dir):
    from hermes_cli.plugins import discover_plugins
    from plugins.computer_use import get_active_provider

    discover_plugins()
    assert [p.name for p in screen_registry.list_providers()] == ["both"]  # type: ignore[attr-defined]
    assert get_active_provider().name == "both"
