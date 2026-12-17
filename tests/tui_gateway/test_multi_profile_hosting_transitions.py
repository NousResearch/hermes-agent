"""Serve / dashboard profile scopes stay authoritative across the first-secondary transition.

Three edges of the fail-closed multi-profile host (review of #111620):

* ``send`` under a routed profile's scope must keep the composed scope (user ``.env`` then external
  secret sources) authoritative — replaying raw ``.env`` reversed that precedence for the request;
* a launch-profile body that enters while the process is still single-profile must keep resolving
  its own credential after a concurrent first secondary flips ``get_secret`` to fail closed
  (``_MULTIPLEX_ACTIVE`` is consulted on every read; the scope decision is made once at entry);
* releasing a runtime scope is per-reset best-effort: a failing terminal reset must not leave the
  previous profile's secrets / HERMES_HOME installed for the next body in that context.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from hermes_constants import hermes_home_key
from tui_gateway import server
from tui_gateway import launch_profile_policy as lpp

A_VAL = "a-only-secret-0001"
B_VAL = "b-only-secret-0002"
ENV_VAL = "systemd-injected-0003"


@pytest.fixture
def two_homes(tmp_path, monkeypatch):
    root = tmp_path / "hermes_home"
    b = root / "profiles" / "b"
    b.mkdir(parents=True)
    (root / ".env").write_text(f"A_ONLY_TOKEN={A_VAL}\n", encoding="utf-8")
    (b / ".env").write_text(f"B_ONLY_TOKEN={B_VAL}\nSHARED_TOKEN=b-dotenv-stale\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("A_ONLY_TOKEN", A_VAL)
    monkeypatch.setenv("INJECTED_TOKEN", ENV_VAL)  # systemd / op run credential injection, no file
    monkeypatch.setattr(server, "_hermes_home", root)
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(lpp, "_snapshot", None)
    monkeypatch.setattr("agent.secret_scope._MULTIPLEX_ACTIVE", False)
    return root, b


def test_send_keeps_external_source_value_over_raw_dotenv(two_homes, monkeypatch):
    """B's ``.env`` and B's secret manager both define SHARED_TOKEN; the installed scope (manager
    wins) survives ``_load_hermes_env`` for the routed ``send``."""
    from hermes_cli import env_loader
    from hermes_cli.send_cmd import _load_hermes_env

    _root, b = two_homes
    # B's secret manager already hydrated for this process (a hydrated home is not re-pulled).
    monkeypatch.setattr(env_loader, "_SECRET_SOURCE_VALUES_BY_HOME",
                        {hermes_home_key(b): {"SHARED_TOKEN": "b-manager-fresh"}})
    # The manager overrides the .env (override_existing): an authoritative name.
    monkeypatch.setattr(env_loader, "_SECRET_SOURCE_RESTORE_BY_HOME",
                        {hermes_home_key(b): {"SHARED_TOKEN": "b-manager-fresh"}})
    monkeypatch.setattr(env_loader, "_APPLIED_HOMES", {hermes_home_key(b)})
    with server._session_profile_runtime_scope({"profile_home": str(b)}):
        from agent.secret_scope import current_secret_scope, get_secret
        assert get_secret("SHARED_TOKEN") == "b-manager-fresh"
        _load_hermes_env()
        assert get_secret("SHARED_TOKEN") == "b-manager-fresh"
        assert current_secret_scope()["B_ONLY_TOKEN"] == B_VAL


def test_launch_body_survives_first_secondary_activation(two_homes):
    """Barrier: the launch RPC enters single-profile, B activates on another thread, the launch RPC
    resumes and still resolves its env-injected credential instead of raising."""
    from agent.secret_scope import get_secret, is_multiplex_active

    _root, b = two_homes
    entered, activated = threading.Event(), threading.Event()
    seen: dict = {}

    def launch_body():
        with server._session_profile_runtime_scope({"profile_home": None}):
            seen["before"] = get_secret("INJECTED_TOKEN")
            entered.set()
            assert activated.wait(10)
            seen["multiplex_now"] = is_multiplex_active()
            seen["after"] = get_secret("INJECTED_TOKEN")
            seen["b_leak"] = get_secret("B_ONLY_TOKEN")

    t = threading.Thread(target=launch_body)
    t.start()
    assert entered.wait(10)
    assert server._profile_home("b") == b  # first secondary: freezes the launch env, flips fail-closed
    activated.set()
    t.join(10)
    assert seen == {"before": ENV_VAL, "multiplex_now": True, "after": ENV_VAL, "b_leak": None}


def test_launch_body_survives_first_secondary_activation_on_the_dashboard(two_homes, monkeypatch):
    pytest.importorskip("fastapi")
    from agent.secret_scope import get_secret
    from hermes_cli import web_server_profiles as wsp

    _root, b = two_homes
    monkeypatch.setattr(wsp, "_resolve_profile_dir", lambda name: b)
    entered, activated = threading.Event(), threading.Event()
    seen: dict = {}

    def launch_request():
        with wsp._config_profile_scope(None):
            seen["before"] = get_secret("INJECTED_TOKEN")
            entered.set()
            assert activated.wait(10)
            seen["after"] = get_secret("INJECTED_TOKEN")

    t = threading.Thread(target=launch_request)
    t.start()
    assert entered.wait(10)
    with wsp._config_profile_scope("b") as scoped:
        assert scoped == b and get_secret("B_ONLY_TOKEN") == B_VAL
    activated.set()
    t.join(10)
    assert seen == {"before": ENV_VAL, "after": ENV_VAL}


def test_release_unbinds_home_secrets_and_terminal_together(two_homes, monkeypatch):
    """Release is one reset of one value: no piece of B (its terminal policy above all) can outlive
    the others on this thread, whichever reset helper a caller has patched."""
    from agent.secret_scope import current_secret_scope
    from hermes_constants import get_hermes_home_override
    from terminal_backends import terminal_scope

    root, b = two_homes
    scopes = server._profile_runtime_scope_tokens(str(b))
    assert current_secret_scope() is not None and get_hermes_home_override() == str(b)
    assert terminal_scope.get_terminal_scope() is not None

    def exploding(_token):
        raise RuntimeError("terminal reset blew up")

    monkeypatch.setattr(terminal_scope, "reset_terminal_scope", exploding)
    server._release_build_profile_scopes(scopes)
    assert terminal_scope.get_terminal_scope() is None
    assert current_secret_scope() is None
    assert get_hermes_home_override() is None
    assert Path(server._hermes_home) == root
