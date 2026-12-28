"""``/agents`` shows the caller's own session; ``--all`` widens it for a configured admin only.

The real handler reads the real process registry and the real delegation registry, and the admin
check is the real slash-access policy of the caller's platform.
"""

import threading
import time
from types import SimpleNamespace

import pytest

from agent.i18n import t
from agent.subagents import background as delegations
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, build_session_key
from terminal_backends.process_registry import ProcessSession, process_registry

_ADMIN, _MEMBER = "111", "222"


def _source(user, platform=Platform.TELEGRAM, chat_type="dm", chat_id=None):
    return SessionSource(platform=platform, user_id=user, chat_id=chat_id or user, chat_type=chat_type)


_OTHERS = {
    "member": _source(_MEMBER),
    "matrix": _source("@bob:example.org", Platform.MATRIX, "group", "!room:example.org"),
}


@pytest.fixture
def busy_runner(monkeypatch):
    """A gateway where the admin's DM, the member's DM and a Matrix room each run an agent, a
    background process and a background delegation, plus one ownerless async job."""
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="tok-TEST")})
    delegations._reset_for_tests()
    gate = threading.Event()
    keys = {name: build_session_key(src) for name, src in {"admin": _source(_ADMIN), **_OTHERS}.items()}
    runner._running_agents = {
        key: SimpleNamespace(session_id=f"sid-{name}", model="m") for name, key in keys.items()}
    monkeypatch.setattr(process_registry, "_running", {
        f"proc-{name}": ProcessSession(id=f"proc-{name}", command=f"sleep {name}", session_key=key,
                                       started_at=time.time())
        for name, key in keys.items()})
    monkeypatch.setattr(process_registry, "_refresh_detached_session", lambda session: session)
    monkeypatch.setattr(process_registry, "_reconcile_local_exit", lambda session: None)
    for name, key in keys.items():
        result = delegations.dispatch_async_delegation(
            goal=f"goal-{name}", context=None, toolsets=None, role="leaf", model="m", session_key=key,
            max_async_children=5, runner=lambda: gate.wait(30) and {})
        assert result["status"] == "dispatched"
    runner._background_tasks = [SimpleNamespace(done=lambda: False)]
    yield runner
    gate.set()
    deadline = time.monotonic() + 5
    while delegations.active_count() and time.monotonic() < deadline:
        time.sleep(0.02)
    delegations._reset_for_tests()
    while not process_registry.completion_queue.empty():
        process_registry.completion_queue.get_nowait()


def _set_admins(runner, admins):
    runner.config.platforms[Platform.TELEGRAM].extra = {"allow_admin_from": admins} if admins else {}


def _shown(text, name):
    return [marker for marker in (f"sid-{name}", f"proc-{name}", f"goal-{name}") if marker in text]


@pytest.mark.asyncio
@pytest.mark.parametrize("admins,command,user", [
    ([], "/agents", _ADMIN), ([], "/agents --all", _ADMIN),
    ([_ADMIN], "/agents", _ADMIN), ([_ADMIN], "/agents --all", _MEMBER),
], ids=["no-admin-list", "no-admin-list-all", "admin-without-all", "member-all"])
async def test_agents_shows_only_the_callers_session(busy_runner, admins, command, user):
    _set_admins(busy_runner, admins)
    text = await busy_runner._handle_agents_command(MessageEvent(text=command, source=_source(user)))

    own, other = ("admin", "member") if user == _ADMIN else ("member", "admin")
    assert len(_shown(text, own)) == 3
    assert _shown(text, other) == [] and _shown(text, "matrix") == []
    assert build_session_key(_source(_MEMBER if user == _ADMIN else _ADMIN)) not in text
    assert t("gateway.agents.active_agents", count=1) in text
    assert t("gateway.agents.async_jobs", count="").strip() not in text  # an ownerless count is not this chat's
    assert (t("gateway.resume.all_requires_admin") in text) is ("--all" in command)


@pytest.mark.asyncio
async def test_agents_in_an_idle_chat_says_nothing_is_running(busy_runner):
    """Work of other chats, the ownerless async job included, does not show even as "not idle"."""
    text = await busy_runner._handle_agents_command(MessageEvent(text="/agents", source=_source("333")))
    assert t("gateway.agents.none") in text


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/agents --all", "/tasks \u2014all"], ids=["plain", "alias-ios-dash"])
async def test_agents_all_shows_every_chat_to_a_configured_admin(busy_runner, command):
    _set_admins(busy_runner, [_ADMIN])
    text = await busy_runner._handle_agents_command(MessageEvent(text=command, source=_source(_ADMIN)))

    assert all(len(_shown(text, name)) == 3 for name in ("admin", "member", "matrix"))
    assert t("gateway.agents.async_jobs", count=1) in text
    assert t("gateway.resume.all_requires_admin") not in text
    # A Matrix key names the room, so it is fingerprinted even in a Telegram reply.
    assert "!room:example.org" not in text and "sha256:" in text
