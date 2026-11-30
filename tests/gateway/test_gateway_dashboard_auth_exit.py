"""A gateway whose dashboard listener the auth gate refuses exits EX_CONFIG (78), not 1 (#142281).

``_configure_auth_gate`` refuses a gated bind with no sign-in provider as ``SystemExit(<message>)``.
Every gateway exit path maps a string code to 1, which the generated units retry forever, and the
gateway's ``os._exit`` never printed the message either. The mount itself keeps raising the message
(the Webapp listener reports it when it falls back; ``test_webapp_specific_address_sign_in``).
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


def test_run_gateway_exits_78_and_prints_why_when_the_dashboard_gate_refuses(
        monkeypatch, capsys, gated_without_provider):
    _stub_run_gateway_shell(monkeypatch)

    async def start_gateway(**_kwargs):
        # The real listener start: binds the private loopback listener and mounts the dashboard.
        runner = types.SimpleNamespace(session_authority=None, session_control_server=None,
                                       session_runtime_descriptor={})
        await run_bootstrap._start_gateway_listener_and_runner(runner, [False], idle_exit=True)
        return True

    monkeypatch.setattr(gateway_run, "start_gateway", start_gateway)

    with pytest.raises(_ProcessExit) as exited:
        gateway_cli.run_gateway()

    assert exited.value.code == 78, "a permanent config refusal must exit EX_CONFIG, not 1"
    err = capsys.readouterr().err
    assert "no auth providers are registered" in err
    assert "dashboard.public_url" in err
