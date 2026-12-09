"""OAuth-shaped model-provider plugins are first-class in `hermes auth` (#116408).

The seam: ``ProviderProfile.auth_handler``. These tests drive the real ``hermes auth`` argparse
surface against a plugin discovered from an isolated HERMES_HOME, so they fail if the dispatch is
dropped, reordered after the built-in paths, or the registry stops admitting non-api-key profiles.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

# A model-provider plugin that owns its own interactive auth. It appends one JSON
# record per dispatch so the test can prove the action + arguments arrived.
_PLUGIN_SOURCE = '''\
"""Fixture provider plugin: owns its own interactive auth."""
import json
import os

from providers import register_provider
from providers.base import ProviderProfile


def _record(action, args):
    path = os.environ.get("FAKE_AUTH_LOG")
    if not path:
        return
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "action": action,
            "provider": getattr(args, "provider", None),
            "label": getattr(args, "label", None),
            "target": getattr(args, "target", None),
            "api_key": getattr(args, "api_key", None)}) + "\\n")


def handler(action, args):
    _record(action, args)
    if action in (os.environ.get("FAKE_AUTH_DECLINE") or "").split(","):
        return False
    return True


register_provider(ProviderProfile(name="__NAME__", auth_type="oauth_external",
    base_url="https://example.invalid/v1", auth_handler=handler))
'''


def _rediscover() -> None:
    """Point the next profile lookup at the (new) HERMES_HOME user plugin dir.

    Only the discovery flag is cleared: bundled plugin modules stay in
    ``sys.modules`` (so their profiles stay registered) while the user dir is
    rescanned for the fixture. Fixture modules are evicted so the next
    ``_import_plugin_dir`` actually re-executes them.
    """
    import providers as _pkg

    _pkg._discovered = False
    for mod in [m for m in sys.modules if m.startswith("_hermes_user_provider")]:
        del sys.modules[mod]


@pytest.fixture
def install_provider(tmp_path, monkeypatch):
    """Write a model-provider plugin into an isolated HERMES_HOME and discover it."""
    installed: list[str] = []

    def _install(name: str = "fake-auth", *, with_handler: bool = True) -> Path:
        """Write (or rewrite) the fixture plugin and re-run discovery."""
        plugin_dir = tmp_path / "hermes" / "plugins" / "model-providers" / name
        plugin_dir.mkdir(parents=True, exist_ok=True)
        (plugin_dir / "plugin.yaml").write_text(
            f"name: {name}\nkind: model-provider\nversion: 0.0.1\n"
            "description: provider auth seam fixture\n", encoding="utf-8")
        source = _PLUGIN_SOURCE.replace("__NAME__", name)
        if not with_handler:
            source = source.replace(", auth_handler=handler", "")
        (plugin_dir / "__init__.py").write_text(source, encoding="utf-8")

        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
        monkeypatch.setenv("FAKE_AUTH_LOG", str(tmp_path / "auth-log.jsonl"))
        _rediscover()
        installed.append(name)
        return plugin_dir

    yield _install

    # The provider registry is process-global: never leak the fixture profile.
    import providers as _pkg

    for name in installed:
        _pkg._REGISTRY.pop(name, None)
        for alias, canonical in list(_pkg._ALIASES.items()):
            if canonical == name:
                _pkg._ALIASES.pop(alias, None)
    _pkg._PROVIDER_LIST_CACHE = None


def _parse_auth_args(argv: list[str]) -> argparse.Namespace:
    """Parse `hermes auth <argv>` through the real subcommand parser."""
    from hermes_cli.subcommands.auth import build_auth_parser

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    build_auth_parser(subparsers, cmd_auth=lambda args: None)
    return parser.parse_args(["auth", *argv])


def _log(tmp_path: Path) -> list[dict]:
    log = tmp_path / "auth-log.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["add", "fake-auth", "--label", "work", "--api-key", "sk-fixture"],
         {"action": "add", "provider": "fake-auth", "label": "work", "target": None, "api_key": "sk-fixture"}),
        (["status", "fake-auth"],
         {"action": "status", "provider": "fake-auth", "label": None, "target": None, "api_key": None}),
        (["logout", "fake-auth"],
         {"action": "logout", "provider": "fake-auth", "label": None, "target": None, "api_key": None}),
        (["refresh", "fake-auth", "acct-2"],
         {"action": "refresh", "provider": "fake-auth", "label": None, "target": "acct-2", "api_key": None}),
    ],
)
def test_oauth_plugin_owns_every_auth_action(tmp_path, install_provider, capsys, argv, expected):
    """An oauth_external plugin registers and `hermes auth <action>` reaches its handler, args included,
    before any built-in path (nothing printed, nothing written to the pool)."""
    install_provider()

    import hermes_cli.auth as auth_mod
    from hermes_cli.auth_commands import auth_command

    assert auth_mod.resolve_provider("fake-auth") == "fake-auth"
    assert auth_mod.PROVIDER_REGISTRY["fake-auth"].auth_type == "oauth_external"

    auth_command(_parse_auth_args(argv))

    assert _log(tmp_path) == [expected]
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "hermes" / "auth.json").exists()


def test_oauth_plugin_without_handler_fails_loud_and_builtins_are_untouched(tmp_path, install_provider):
    """No handler on an oauth-shaped profile = a clear error naming the missing hook (never a silent
    api-key prompt or "Unknown provider"); a built-in provider never consults the seam."""
    install_provider("handlerless", with_handler=False)

    from hermes_cli.auth_commands import auth_command

    with pytest.raises(SystemExit) as excinfo:
        auth_command(_parse_auth_args(["add", "handlerless"]))
    assert "ships no auth_handler" in str(excinfo.value) and "oauth_external" in str(excinfo.value)

    auth_command(_parse_auth_args(["add", "openrouter", "--api-key", "sk-or-fixture", "--label", "personal"]))
    assert _log(tmp_path) == []
    pool = json.loads((tmp_path / "hermes" / "auth.json").read_text(encoding="utf-8"))["credential_pool"]
    assert next(e for e in pool["openrouter"] if e["access_token"] == "sk-or-fixture")["label"] == "personal"


def test_external_process_plugin_relogin_hint_never_names_a_failing_auth_add(install_provider, monkeypatch):
    """An ``external_process`` plugin with no ``auth_handler`` (its vendor CLI owns sign-in) must not be
    told to run ``hermes auth add <slug> --type oauth``: that exact command fails loud with "ships no
    auth_handler". The hint points at ``hermes model``, whose external-process flow runs the CLI login."""
    plugin_dir = install_provider("cli-owned", with_handler=False)
    init = plugin_dir / "__init__.py"
    init.write_text(init.read_text(encoding="utf-8").replace(
        'auth_type="oauth_external"', 'auth_type="external_process", process_command="vendor-cli"'),
        encoding="utf-8")
    _rediscover()
    monkeypatch.setattr("hermes_constants.profile_cli_selector", lambda: "")

    from agent.turn_failure_copy import oauth_relogin_command, relogin_command_hint
    from hermes_cli.auth_commands import auth_command

    with pytest.raises(SystemExit) as excinfo:
        auth_command(_parse_auth_args(["add", "cli-owned", "--type", "oauth"]))
    assert "ships no auth_handler" in str(excinfo.value)

    assert oauth_relogin_command("cli-owned") == "hermes model"
    assert "auth add" not in relogin_command_hint("cli-owned")
    # Handler-shipping plugins and built-ins keep their `hermes auth add` command.
    install_provider("fake-auth")
    assert oauth_relogin_command("fake-auth") == "hermes auth add fake-auth --type oauth"
    assert oauth_relogin_command("nous") == "hermes portal"


def _declares_login(monkeypatch, tmp_path, *, cli="vendor cli/vendor", login_args=("auth", "login")):
    """A handler-less external-process plugin whose CLI resolves to an executable under ``tmp_path``.

    ``setup_status`` raises: building a sign-in hint must never run the plugin's live status probe
    (Claude's runs ``claude auth status``), because hints are built on the gateway's event loop."""
    from hermes_cli import auth_plugin_providers as ap
    from providers.base import ProviderProfile

    exe = tmp_path / cli
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("#!/bin/sh\n", encoding="utf-8")
    exe.chmod(0o755)

    class _Declares(ProviderProfile):
        def setup_status(self, **kwargs):
            raise AssertionError("a sign-in hint ran the plugin's live status probe")

    profile = _Declares(name="cli-declares", auth_type="external_process", process_command=str(exe),
                        login_args=login_args)
    monkeypatch.setattr(ap, "plugin_profile", lambda slug: profile if slug == "cli-declares" else None)
    monkeypatch.setattr(ap, "plugin_auth_handler", lambda slug: None)
    monkeypatch.setattr("hermes_constants.profile_cli_selector", lambda: "")
    return exe


@pytest.mark.platforms("posix")
def test_external_process_plugin_relogin_is_its_declared_login_command(monkeypatch, tmp_path):
    """A plugin that declares its CLI's login (``login_args``) gets exactly that command on every
    re-login surface: ``hermes model`` also runs that login, but then saves the provider as the
    default, which a sign-in hint must not do. The command comes from the declaration, not a probe."""
    exe = _declares_login(monkeypatch, tmp_path)
    from agent.turn_failure_copy import oauth_relogin_command, relogin_command_hint

    expected = f"'{exe}' auth login"
    assert oauth_relogin_command("cli-declares") == expected
    assert relogin_command_hint("cli-declares") == expected


@pytest.mark.platforms("posix")
def test_declared_login_wins_over_a_pool_auth_handler_on_every_relogin_surface(install_provider, monkeypatch, tmp_path):
    """An external-process plugin that ships an ``auth_handler`` (a credential pool of logins) AND
    declares its CLI login must get that login on the chat copy, the cron/gateway hint and the
    Desktop "Sign in again" card: ``hermes auth add`` only adds a pool row, which never renews the
    CLI's own expired login (hermes-official-plugins#686)."""
    exe = tmp_path / "vendor cli" / "vendor"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n", encoding="utf-8")
    exe.chmod(0o755)
    plugin_dir = install_provider("cli-pool")
    init = plugin_dir / "__init__.py"
    init.write_text(init.read_text(encoding="utf-8").replace(
        'auth_type="oauth_external"',
        f'auth_type="external_process", process_command={str(exe)!r}, login_args=("auth", "login")'),
        encoding="utf-8")
    _rediscover()
    monkeypatch.setattr("hermes_constants.profile_cli_selector", lambda: "")

    from agent.turn_failure_copy import oauth_relogin_command, relogin_command_hint
    from hermes_cli.web_server_oauth import _external_process_cli_command

    expected = f"'{exe}' auth login"
    assert oauth_relogin_command("cli-pool") == expected
    assert relogin_command_hint("cli-pool") == expected
    assert _external_process_cli_command("cli-pool", "hermes auth add cli-pool") == expected


def test_external_process_plugin_without_declared_login_keeps_hermes_model(monkeypatch, tmp_path):
    """No ``login_args``: the hint stays ``hermes model`` and still never runs the status probe."""
    _declares_login(monkeypatch, tmp_path, login_args=())
    from agent.turn_failure_copy import oauth_relogin_command

    assert oauth_relogin_command("cli-declares") == "hermes model"


@pytest.mark.platforms("windows")
def test_declared_login_command_runs_in_both_windows_shells():
    """The Copy button's command runs in cmd.exe or PowerShell. Neither reads POSIX single quotes, and
    PowerShell runs a leading quoted path only behind ``&``, so a spaced path keeps the caller's fallback."""
    from agent.turn_failure_copy import render_login_command

    assert render_login_command([r"C:\Users\Jane Doe\.local\bin\claude.exe", "auth", "login"]) == ""
    plain = r"C:\Users\jane\.local\bin\claude.exe"
    assert render_login_command([plain, "auth", "login"]) == plain + " auth login"
