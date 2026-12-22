"""A gateway whose private dashboard listener the auth gate refuses prints why and exits EX_CONFIG (78),
or 1 when a restart may register a provider (#142281).

The gate raises ``DashboardAuthRefusal``, a ``SystemExit`` carrying the message, which the Webapp listener
reports when it falls back (``test_webapp_specific_address_sign_in``).
"""
import types

import pytest

import gateway.run as gateway_run
import hermes_cli.gateway as gateway_cli
from gateway import run_bootstrap


@pytest.fixture
def gated_without_provider(monkeypatch):
    """The reporter's config: an external ``dashboard.public_url`` engages the gate on the loopback
    listener, and no provider is registered."""
    from hermes_cli import dashboard_auth
    from hermes_constants import get_hermes_home

    monkeypatch.delenv("HERMES_DESKTOP", raising=False)
    monkeypatch.delenv("HERMES_DASHBOARD_PUBLIC_URL", raising=False)
    (get_hermes_home() / "config.yaml").write_text(
        "dashboard:\n  public_url: https://dashboard.example.invalid\n", encoding="utf-8")
    monkeypatch.setattr(dashboard_auth, "list_providers", list)


class _ProcessExit(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def _stub_run_gateway_shell(monkeypatch):
    """Neutralise what ``run_gateway`` does around ``start_gateway`` (host guards, unit refresh)."""
    for name in ("_guard_official_docker_root_gateway", "_attach_to_host_gateway_or_guard",
                 "_guard_supervised_gateway_conflict", "_guard_existing_gateway_process_conflict",
                 "_apply_startup_watchdog_config", "_respawn_storm_backoff"):
        monkeypatch.setattr(gateway_cli, name, lambda *a, **k: None)
    monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda *a, **k: False)
    monkeypatch.setattr(gateway_cli, "_stdin_is_tty", lambda: False)
    monkeypatch.setattr(gateway_cli, "_windows_console_window_attached", lambda: False)
    monkeypatch.setattr(gateway_cli, "_windows_gateway_breakaway_state", lambda: None)
    monkeypatch.setattr(gateway_cli, "_windows_gateway_should_absorb_console_controls", lambda: False)
    monkeypatch.setattr(gateway_cli, "_gateway_detached_env", lambda: False)
    monkeypatch.setattr(gateway_cli, "is_linux", lambda: False)
    monkeypatch.setattr(gateway_cli, "_make_exit_diag", lambda: (lambda *a, **k: None))
    monkeypatch.setattr(gateway_run, "_exit_after_graceful_shutdown",
                        lambda code: (_ for _ in ()).throw(_ProcessExit(code)))


def _write_plugin(home, name, source):
    plugin = home / "plugins" / name
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: 0.1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(source, encoding="utf-8")


def _run_gateway_through_the_listener(monkeypatch, capsys):
    _stub_run_gateway_shell(monkeypatch)

    async def start_gateway(**_kwargs):
        # The real listener start: binds the private loopback listener, whose dashboard mount the gate refuses.
        runner = types.SimpleNamespace(session_authority=None, session_control_server=None,
                                       session_runtime_descriptor={})
        await run_bootstrap._start_gateway_listener_and_runner(runner, [False], idle_exit=True)
        return True

    monkeypatch.setattr(gateway_run, "start_gateway", start_gateway)
    with pytest.raises(_ProcessExit) as exited:
        gateway_cli.run_gateway()
    return exited.value.code, capsys.readouterr().err


def test_run_gateway_exits_78_and_prints_why_when_the_dashboard_gate_refuses(
        monkeypatch, capsys, gated_without_provider):
    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home

    # Installed but not enabled: recorded with an error, yet never loaded, so not a failed load.
    _write_plugin(get_hermes_home(), "not_enabled", "def register(ctx):\n    pass\n")
    discover_plugins(force=True)
    code, err = _run_gateway_through_the_listener(monkeypatch, capsys)

    assert code == 78, "a permanent config refusal must exit EX_CONFIG, not 1"
    assert "no auth providers are registered" in err
    assert "dashboard.public_url" in err


def test_a_failed_plugin_load_keeps_the_restartable_exit(monkeypatch, capsys, gated_without_provider):
    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    _write_plugin(home, "broken_signin", "def register(ctx):\n    raise RuntimeError()\n")
    _write_plugin(home, "leaky_signin", "def register(ctx):\n    raise RuntimeError("
                  "'https://user:' + 'hun' + 'ter2' + '@idp.example.invalid/jwks?token=' + 'Q' * 24)\n")
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write("plugins:\n  enabled: [broken_signin, leaky_signin]\n")
    discover_plugins(force=True)

    code, err = _run_gateway_through_the_listener(monkeypatch, capsys)

    assert code == 1, "a provider plugin that failed to load may load on the next start"
    assert "broken_signin failed to load" in err
    assert "leaky_signin failed to load" in err
    assert "hun" + "ter2" not in err and "Q" * 24 not in err


def test_plugin_loading_that_never_finished_keeps_the_restartable_exit(
        monkeypatch, capsys, gated_without_provider):
    code, err = _run_gateway_through_the_listener(monkeypatch, capsys)

    assert code == 1
    assert "plugin loading has not finished" in err


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("key", ["locked_signin", "auth/locked_signin"])
def test_a_plugin_directory_discovery_could_not_read_keeps_the_restartable_exit(
        monkeypatch, capsys, gated_without_provider, key):
    """Discovery skips an unreadable plugin directory and still finishes: the provider it may hold
    was never seen, so the refusal is not the configuration's verdict (#162096). A category leaf
    (``auth/locked_signin``) sits at the depth cap, where a manifest probe that reads "missing"
    would drop it without a word."""
    import os

    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses directory permission checks")
    home = get_hermes_home()
    locked = home / "plugins" / key
    locked.mkdir(parents=True)
    (locked / "plugin.yaml").write_text("name: locked_signin\nversion: 0.1.0\n", encoding="utf-8")
    (locked / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"plugins:\n  enabled: [{key}]\n")
    locked.chmod(0o000)
    try:
        discover_plugins(force=True)
    finally:
        locked.chmod(0o700)

    code, err = _run_gateway_through_the_listener(monkeypatch, capsys)

    assert code == 1, "a directory discovery could not read may hold a provider the next start finds"
    assert f"plugin directory {locked} could not be read" in err


def test_the_refusal_names_why_each_bundled_provider_declined(monkeypatch, capsys, gated_without_provider):
    """Every bundled provider records why it declined; the refusal shows them, not only nous (#88959)."""
    from hermes_cli.plugins import discover_plugins
    from hermes_constants import get_hermes_home

    with (get_hermes_home() / "config.yaml").open("a", encoding="utf-8") as config:
        config.write("  basic_auth:\n    username: admin\n")
    discover_plugins(force=True)

    code, err = _run_gateway_through_the_listener(monkeypatch, capsys)

    assert code == 78
    assert "  • basic: dashboard.basic_auth.username is set but neither password_hash nor password" in err
