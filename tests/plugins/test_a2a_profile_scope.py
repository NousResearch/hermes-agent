"""A2A_REPLY_TIMEOUT, A2A_MAX_PINGPONG_TURNS and A2A_RATE_LIMIT follow the serving profile.

Regression for #160354. Under the multiplexed gateway ``os.environ`` is the launch profile's, and the
HTTP / watchdog threads never inherit the profile secret scope, so a served profile's own ``.env``
value was ignored in favour of the launch profile's.
"""

import threading

import pytest

from agent.secret_scope import (
    reset_secret_scope,
    set_multiplex_active,
    set_secret_scope,
)
from gateway.config import PlatformConfig
from plugins.platforms.a2a import adapter as adapter_mod
from plugins.platforms.a2a import protocol
from plugins.platforms.a2a.adapter import A2AAdapter

_SERVED = {"A2A_REPLY_TIMEOUT": "1500", "A2A_MAX_PINGPONG_TURNS": "1", "A2A_RATE_LIMIT": "1"}


@pytest.fixture(autouse=True)
def _launch_profile_env(monkeypatch):
    """The launch profile's values, which is all ``os.environ`` holds under multiplexing."""
    monkeypatch.setenv("A2A_REPLY_TIMEOUT", "300")
    monkeypatch.setenv("A2A_MAX_PINGPONG_TURNS", "5")
    monkeypatch.setenv("A2A_RATE_LIMIT", "60")
    set_multiplex_active(True)
    yield
    set_multiplex_active(False)


def _build_served_adapter(scope: dict, extra: dict | None = None) -> A2AAdapter:
    """Construct the adapter inside the serving profile's scope, like the gateway does."""
    token = set_secret_scope(scope)
    try:
        return A2AAdapter(PlatformConfig(enabled=True, extra=extra or {}))
    finally:
        reset_secret_scope(token)


def _on_http_thread(fn):
    """Run ``fn`` on a fresh OS thread, which inherits no profile scope (like do_POST)."""
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as exc:  # surfaced to the test thread below
            box["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


def test_reply_window_uses_the_served_profile_value():
    # Relies on get_scoped_secret's unscoped fallback to os.environ: an unscoped thread sees the launch
    # profile's 300 s, which is the pre-fix behaviour this test guards against.
    adapter = _build_served_adapter(_SERVED)
    assert _on_http_thread(adapter_mod._reply_timeout) == 300.0
    assert _on_http_thread(lambda: adapter._in_scope(adapter_mod._reply_timeout)) == 1500.0


def test_served_agent_timeout_is_captured_in_scope():
    adapter = _build_served_adapter(_SERVED, {"agents": {"dev": {"profile": "dev", "tenant": "dev"}}})
    assert adapter._agents["dev"]["timeout"] == 1500


def test_orphan_sweep_grace_follows_the_served_reply_window():
    adapter = _build_served_adapter(_SERVED)
    seen = []
    adapter.tasks.fail_orphans = lambda timeout, exclude=None: seen.append(timeout) or []  # type: ignore[method-assign]
    _on_http_thread(adapter._fail_orphans_once)
    assert seen == [1500.0]


def test_anti_loop_cap_uses_the_served_profile_value(monkeypatch):
    monkeypatch.setattr(protocol, "persist_message", lambda *a, **k: None)
    monkeypatch.setattr(protocol, "logged_input", lambda *a, **k: False)
    adapter = _build_served_adapter(_SERVED, {"agents": {"dev": {"profile": "dev", "tenant": "dev"}}})
    agent = adapter._agents["dev"]
    adapter._forward_to_profile = lambda *a, **k: ("dev reply", protocol.STATE_COMPLETED)  # type: ignore[method-assign]

    def send(text):
        msg = protocol.text_message(protocol.ROLE_USER, text, context_id="ctx-scoped-cap")
        task, _ = adapter._prepare_task({"tenant": "dev", "message": dict(msg)}, "peer-x", agent=agent)
        return task["status"]["state"]

    # The served profile allows 1 turn; the launch profile's 5 would have let the second one through.
    states = _on_http_thread(lambda: [send("hello"), send("again")])
    assert states == [protocol.STATE_COMPLETED, protocol.STATE_REJECTED]


def test_rate_limit_uses_the_served_profile_value():
    adapter = _build_served_adapter(_SERVED)
    allowed = _on_http_thread(
        lambda: [adapter._in_scope(adapter._rate_limiter.allow, "peer-x") for _ in range(2)]
    )
    assert allowed == [True, False]


def test_default_profile_without_a_scope_keeps_the_process_env():
    """The default profile builds unscoped under multiplexing; its env is its own."""
    adapter = A2AAdapter(PlatformConfig(enabled=True, extra={}))
    assert _on_http_thread(lambda: adapter._in_scope(adapter_mod._reply_timeout)) == 300.0
    assert _on_http_thread(lambda: adapter._in_scope(protocol.max_pingpong_turns)) == 5
    assert _on_http_thread(lambda: adapter._in_scope(adapter._rate_limiter.allow, "p")) is True


def test_served_profile_without_the_setting_never_borrows_the_launch_value():
    """A scope that omits the key falls to the module default, not the launch profile's value."""
    adapter = _build_served_adapter({})
    assert _on_http_thread(lambda: adapter._in_scope(adapter_mod._reply_timeout)) == 300.0
    assert _on_http_thread(lambda: adapter._in_scope(protocol.max_pingpong_turns)) == protocol._DEFAULT_MAX_PINGPONG
