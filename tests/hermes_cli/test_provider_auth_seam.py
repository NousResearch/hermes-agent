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


def test_sign_in_line_keeps_the_login_env_on_every_platform():
    """A profile whose login lives in its own config folder must sign THAT folder in: Windows renders
    PowerShell's ``$env:`` form (``&`` runs the quoted path), never a POSIX line or one without the env."""
    from agent.turn_failure_copy import login_command_line, powershell_command_line

    exe = r"C:\Users\Jane Doe\.local\bin\claude.exe"
    env = {"CLAUDE_CONFIG_DIR": r"C:\Users\Jane Doe\.claude-work"}
    assert login_command_line([exe, "auth", "login"], env, windows=True) == (
        r"$env:CLAUDE_CONFIG_DIR='C:\Users\Jane Doe\.claude-work'; & 'C:\Users\Jane Doe\.local\bin\claude.exe' auth login")
    assert powershell_command_line([exe, "auth", "login"]) == r"& 'C:\Users\Jane Doe\.local\bin\claude.exe' auth login"
    # PowerShell expands $ and backticks inside double quotes: these paths must stay literal.
    assert powershell_command_line([r"C:\Jane $Dev\claude.exe", "auth", "login"], {"CLAUDE_CONFIG_DIR": r"C:\O'Neil `x"}) == (
        r"$env:CLAUDE_CONFIG_DIR='C:\O''Neil `x'; & 'C:\Jane $Dev\claude.exe' auth login")
    assert login_command_line(["/opt/claude", "auth", "login"], {"CLAUDE_CONFIG_DIR": "/a b"}, windows=False) == (
        "CLAUDE_CONFIG_DIR='/a b' /opt/claude auth login")


def test_a_cli_providers_rejected_login_gets_no_api_key_advice(monkeypatch, tmp_path):
    """The reply already names the CLI's sign-in: the classic CLI must not add "Your API key was rejected…
    Run: hermes setup" under it, since the provider never had a key."""
    from types import SimpleNamespace

    from agent.error_classifier import FailoverReason
    from agent.turn_recovery import _print_nonretryable_auth_guidance

    _declares_login(monkeypatch, tmp_path)
    lines: list[str] = []
    agent = SimpleNamespace(log_prefix="", _vprint=lambda line, **_: lines.append(line))
    classified = SimpleNamespace(error_context={}, reason=FailoverReason.auth, billing_unverified=False, is_auth=True)
    _print_nonretryable_auth_guidance(agent, classified, status_code=401, provider="cli-declares",
                                      base_url="process://cli-declares", model="sonnet")
    assert not any("API key" in line or "hermes setup" in line for line in lines), lines


@pytest.mark.parametrize("code", ["missing_external_process_cli", "pool_signed_out"])
def test_cli_and_tui_show_a_cli_providers_refusal_as_worded(code):
    """No fallback answered, so the user reads the refusal: CLI (``format_auth_error``) and TUI (the agent-build
    error event) print the provider's sentence alone; a trailing ``hermes model`` / ``hermes setup`` would
    contradict the install or sign-in step it names."""
    from hermes_cli.auth_constants import AuthError
    from hermes_cli.auth import format_auth_error
    from tui_gateway.user_messages import agent_init_failed_message

    reason = "Every login in this profile's 'vendor-cli' pool is signed out. Sign one in again with `vendor login`."
    exc = AuthError(reason, provider="vendor-cli", code=code, relogin_required=code == "pool_signed_out")
    assert format_auth_error(exc) == reason
    assert agent_init_failed_message(exc) == reason


_CLI_STEPS_SOURCE = '''\
from providers import register_provider
from providers.base import ProviderProfile


class _Vendor(ProviderProfile):
    def missing_command_hint(self):
        return "Install Vendor with `vendor-installer --now`, then try again."

    def login_env(self):
        return {"VENDOR_HOME": "/srv/vendor logins/work"}



def _classify(error, **_):
    return {"reason": "auth", "retryable": False, "should_fallback": False,
            "error_context": {"display_message": "Vendor isn't signed in. Sign in with `vendor login`."}}


register_provider(_Vendor(name="cli-steps", display_name="Vendor CLI", auth_type="external_process",
                          base_url="process://cli-steps", process_command=__COMMAND__, login_args=("auth", "login"),
                          classify_api_error=_classify))
'''


def _install_cli_steps(install_provider, command):
    plugin_dir = install_provider("cli-steps")
    (plugin_dir / "__init__.py").write_text(_CLI_STEPS_SOURCE.replace("__COMMAND__", repr(command)), encoding="utf-8")
    _rediscover()


@pytest.mark.platforms("posix")
def test_a_cli_plugin_names_its_own_install_and_sign_in_steps(install_provider, monkeypatch, tmp_path):
    """The plugin knows how its CLI is installed and where THIS profile's login lives; the missing-CLI
    refusal and every sign-in hint say exactly that instead of "Install it" / a sign-in to the default place."""
    bin_dir = tmp_path / "bin"
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setattr("agent.anthropic_adapter.find_claude_code_cli", lambda command=None: None)
    monkeypatch.setattr("hermes_constants.profile_cli_selector", lambda: "")
    _install_cli_steps(install_provider, "vendor")
    from agent.turn_failure_copy import oauth_relogin_command
    from hermes_cli.auth import resolve_external_process_provider_credentials
    from hermes_cli.auth_constants import AuthError

    with pytest.raises(AuthError) as missing:
        resolve_external_process_provider_credentials("cli-steps")
    assert missing.value.code == "missing_external_process_cli"
    assert str(missing.value) == ("Vendor CLI needs the `vendor` command, and Hermes can't find it. "
                                  "Install Vendor with `vendor-installer --now`, then try again.")

    bin_dir.mkdir()
    (bin_dir / "vendor").write_text("#!/bin/sh\n", encoding="utf-8")
    (bin_dir / "vendor").chmod(0o755)
    assert oauth_relogin_command("cli-steps") == f"VENDOR_HOME='/srv/vendor logins/work' {bin_dir / 'vendor'} auth login"


def test_a_provider_worded_refusal_is_the_whole_chat_reply(install_provider, monkeypatch, tmp_path):
    """A provider hook's ``display_message`` replaces the generic "rejected your sign-in ... Provider said: HTTP 401"
    pair, so the chat names the provider's one next step (the sign-in for this profile's own login)."""
    _install_cli_steps(install_provider, "vendor")
    from agent.error_classifier import classify_api_error
    from agent.turn_failure_copy import nonretryable_copy

    class _SignedOut(RuntimeError):
        status_code = 401

    verdict = classify_api_error(_SignedOut("no login (native: Not logged in)"), provider="cli-steps", model="m")
    assert nonretryable_copy(verdict, provider="cli-steps", model="m", summary="HTTP 401: no login") == (
        "Vendor isn't signed in. Sign in with `vendor login`.")
