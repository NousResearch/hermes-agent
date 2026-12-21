"""Dashboard routers that read a named profile's config/credentials run under that profile's FULL
scope (home + secrets) and never mutate the dashboard process environment.

Regression for the cross-profile leak class in ``hermes dashboard`` / ``hermes serve``:
``_config_profile_scope`` bound only HERMES_HOME, so ``GET /api/config?profile=B`` expanded B's
``${VAR}`` refs to the DEFAULT profile's plaintext credentials (its ``os.environ``), and console
``send`` for B (``send_cmd._load_hermes_env``) copied B's ``.env`` into the shared process env with
``override=True``, so every later default-profile read saw B's tokens.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from starlette.testclient import TestClient

A_VAL = "a-only-secret-0001"
B_VAL = "b-only-secret-0002"


@pytest.fixture
def two_homes(tmp_path, monkeypatch):
    root = tmp_path / "hermes_home"
    b = root / "profiles" / "b"
    b.mkdir(parents=True)
    (root / ".env").write_text(f"A_ONLY_TOKEN={A_VAL}\n", encoding="utf-8")
    (b / ".env").write_text(f"B_ONLY_TOKEN={B_VAL}\nTELEGRAM_BOT_TOKEN=b-telegram-token\n", encoding="utf-8")
    for home in (root, b):
        (home / "config.yaml").write_text(
            "model:\n  default: openai/gpt-4o-mini\n  api_key: ${A_ONLY_TOKEN}\n"
            "custom_probe:\n  a_ref: ${A_ONLY_TOKEN}\n  b_ref: ${B_ONLY_TOKEN}\n",
            encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("A_ONLY_TOKEN", A_VAL)  # the dashboard process loaded its own .env
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    from agent import secret_scope
    from tui_gateway import launch_profile_policy as lpp
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", False)
    monkeypatch.setattr(lpp, "_snapshot", None)
    from hermes_cli import config as cfg_mod
    for attr in ("_CONFIG_CACHE", "_config_cache"):
        if hasattr(cfg_mod, attr):
            monkeypatch.setattr(cfg_mod, attr, None if not isinstance(getattr(cfg_mod, attr), dict) else {})
    return root, b


@pytest.fixture
def client(two_homes):
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def test_get_config_for_named_profile_expands_only_its_own_secrets(client, two_homes):
    from agent.secret_scope import is_multiplex_active

    resp = client.get("/api/config?profile=b")
    assert resp.status_code == 200, resp.text
    probe = resp.json()["custom_probe"]
    assert probe["b_ref"] == B_VAL
    assert probe["a_ref"] == "${A_ONLY_TOKEN}"  # not the dashboard profile's value
    # Hosting a second profile flipped the process to fail-closed; environ is untouched.
    assert is_multiplex_active()
    assert os.environ["A_ONLY_TOKEN"] == A_VAL and "B_ONLY_TOKEN" not in os.environ

    # The dashboard's own profile still resolves its own value (frozen launch env).
    probe_a = client.get("/api/config").json()["custom_probe"]
    assert probe_a["a_ref"] == A_VAL and probe_a["b_ref"] == "${B_ONLY_TOKEN}"


def test_console_send_for_named_profile_does_not_write_process_env(two_homes, monkeypatch):
    """``send`` loads the target profile's ``.env`` for the gateway config loader; inside a
    multi-profile host that must land in the request's scope, never ``os.environ``."""
    from hermes_cli.web_routers.chat_ws import _execute_console_line

    _root, _b = two_homes
    seen = {}

    def fake_send(args):
        from hermes_cli import send_cmd
        from gateway.config import _getenv
        send_cmd._load_hermes_env()
        seen["loader_sees"] = _getenv("TELEGRAM_BOT_TOKEN")
        seen["environ_has"] = "TELEGRAM_BOT_TOKEN" in os.environ
        seen["home"] = Path(os.environ.get("HERMES_HOME", ""))
        return '{"success": true}'

    class Engine:
        def execute(self, line, *, confirmed=False):
            import argparse
            return fake_send(argparse.Namespace())

    _execute_console_line(Engine(), "send --to telegram hi", confirmed=False, profile="b")
    assert seen["loader_sees"] == "b-telegram-token"  # the loader gets B's token through the scope
    assert seen["environ_has"] is False  # and the dashboard process env never learns it
    assert "B_ONLY_TOKEN" not in os.environ


def _native_ticket(home):
    from types import SimpleNamespace
    return SimpleNamespace(state=SimpleNamespace(native_http_principal={"profile_id": str(home.resolve())}))


@pytest.mark.parametrize("selector", [None, "", "current"])
def test_secondary_native_ticket_implicit_selector_expands_only_the_ticket_profiles_secrets(two_homes, selector):
    """R16: under a secondary-profile native ticket, a nested ``_config_profile_scope(None/''/current)``
    installed the LAUNCH profile's secret scope, so B's YAML expanded with A's credentials."""
    from hermes_cli.config import load_config
    from hermes_cli.dashboard_auth.native_http import native_profile_scope
    from hermes_cli.web_server_profiles import _config_profile_scope

    _root, b = two_homes
    environ_before = dict(os.environ)
    with native_profile_scope(_native_ticket(b)), _config_profile_scope(selector):
        probe = load_config()["custom_probe"]
    assert probe["b_ref"] == B_VAL  # present only in the ticket profile's .env
    assert probe["a_ref"] == "${A_ONLY_TOKEN}"  # missing in B: never borrowed from the launch profile
    assert dict(os.environ) == environ_before


def test_concurrent_launch_and_secondary_native_requests_keep_their_own_secrets(two_homes):
    import threading

    from hermes_cli.config import load_config
    from hermes_cli.dashboard_auth.native_http import native_profile_scope
    from hermes_cli.web_server_profiles import _config_profile_scope

    root, b = two_homes
    barrier, seen = threading.Barrier(2, timeout=10), {}

    def request(name, home):
        with native_profile_scope(_native_ticket(home)), _config_profile_scope(None):
            barrier.wait()  # both scopes are live at once
            seen[name] = load_config()["custom_probe"]

    threads = [threading.Thread(target=request, args=args) for args in (("a", root), ("b", b))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert seen["a"] == {"a_ref": A_VAL, "b_ref": "${B_ONLY_TOKEN}"}
    assert seen["b"] == {"a_ref": "${A_ONLY_TOKEN}", "b_ref": B_VAL}


def test_attempted_command_helper_profile_hydrates_off_loop_on_request(two_homes, monkeypatch):
    """F7: a secondary profile whose only blocker is a warning-only ``secrets.command`` helper
    reports ready via ``secret_sources_ready`` without a loaded snapshot (#166299). A dashboard
    request must still retry it off the event loop and set ``_PULLED_FOR_REQUEST``, or the request
    scope hydrates (reruns the helper) inline on the loop on every ``?profile=`` request."""
    import asyncio
    import threading

    from agent.secret_sources import registry
    from hermes_cli import env_loader
    from hermes_constants import hermes_home_key

    root, b = two_homes
    payload = root / "f7-command-helper.txt"
    payload.write_text("F7_TOKEN is not a KEY=VALUE map yet\n")
    helper = root / "f7-command-helper.sh"
    helper.write_text(f"#!/bin/sh\ncat {payload}\n")
    helper.chmod(0o755)
    (b / "config.yaml").write_text(
        "secrets:\n"
        "  command:\n"
        "    enabled: true\n"
        f"    command: {helper}\n"
    )
    registry._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()
    try:
        env_loader.hydrate_profile_secret_sources(b)  # first pass: attempted, not applied
        key = hermes_home_key(b)
        assert key not in env_loader._APPLIED_HOMES
        assert key in env_loader._ATTEMPTED_HOMES
        assert env_loader.secret_sources_ready(b) is True
        assert env_loader._loaded_snapshot(key) is None

        calls: list[int] = []
        loop_thread: dict[str, int] = {}
        real_hydrate = env_loader.hydrate_profile_secret_sources

        def spy(home):
            calls.append(threading.get_ident())
            return real_hydrate(home)

        monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", spy)

        async def request():
            loop_thread["id"] = threading.get_ident()
            from hermes_cli.web_server_profiles import (
                _PULLED_FOR_REQUEST,
                _config_profile_scope,
                prepare_requested_profile_secrets,
            )
            token = _PULLED_FOR_REQUEST.set(None)
            try:
                await prepare_requested_profile_secrets("b")
                pulled = _PULLED_FOR_REQUEST.get()
                with _config_profile_scope("b") as scoped:
                    assert scoped.resolve() == b.resolve()
                return pulled
            finally:
                _PULLED_FOR_REQUEST.reset(token)

        pulled = asyncio.run(request())
        assert pulled == key
        assert len(calls) == 1, "request pulled the profile more than once"
        assert all(tid != loop_thread["id"] for tid in calls), "hydrate ran on the event loop"
    finally:
        env_loader.reset_secret_source_cache()
        registry._reset_registry_for_tests()
