"""A disk that stalls in a ``bot_relay`` write must not park the gateway loop (#149652)."""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from bots import relay
from gateway import session_authorities as authorities
from gateway import session_bot
from gateway.session_controls import AuthorityConnection
from persistence.core.errors import AuthorityRefusal
from tests.waiting import async_wait_until

ROW = {"profile": "helper", "connection_id": "conn-1"}


@pytest.fixture
def connection(tmp_path, monkeypatch):
    monkeypatch.setattr(authorities, "require_serving", lambda authority: _serving(authority))
    monkeypatch.setattr(authorities, "served_profile_name", lambda home: "default")
    monkeypatch.setattr(session_bot, "_home", lambda *args: None)
    monkeypatch.setattr(session_bot, "authority_persistence",
                        lambda authority: SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path)))
    authority = SimpleNamespace(retired=False)
    return SimpleNamespace(authority=authority, actor=SimpleNamespace(capabilities={"session:control"}))


def _serving(authority):
    if authority.retired:
        raise AuthorityRefusal("runtime_retired")


def roster(tmp_path):
    return json.loads((tmp_path / "bot_relay" / "roster.json").read_text())["agents"]


@pytest.fixture
def stalled(monkeypatch):
    """Every write waits for ``release``, as an fsync does on a stalled disk; a loop it parks never
    gets to release it, and the write gives up."""
    release, entered, real = threading.Event(), threading.Event(), relay._atomic_write_json

    def write(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return real(*args, **kwargs)

    monkeypatch.setattr(relay, "_atomic_write_json", write)
    yield SimpleNamespace(release=release, entered=entered)
    release.set()


async def _entered(stalled):
    await async_wait_until(stalled.entered.is_set, timeout=10)


async def _yield():
    for _ in range(20):
        await asyncio.sleep(0)


@pytest.mark.parametrize("method,params", [
    ("bot_roster", {"agents": [ROW]}),
    ("bot_reply", {"id": "a" * 32, "reply": "hi"}),
])
def test_a_stalled_write_leaves_the_loop_running(connection, stalled, method, params):
    async def run():
        call = asyncio.create_task(getattr(AuthorityConnection, method)(connection, None, params))
        await _entered(stalled)
        assert not call.done()  # the write is stuck, and this coroutine still runs
        stalled.release.set()
        return await call

    assert asyncio.run(run()) in ({"count": 1}, {"ok": True})


def test_calls_land_in_arrival_order(connection, stalled, tmp_path):
    async def run():
        calls = [asyncio.create_task(AuthorityConnection.bot_roster(
            connection, None, {"agents": [{**ROW, "profile": f"p{n}"}]})) for n in range(5)]
        await _entered(stalled)
        stalled.release.set()
        await asyncio.gather(*calls)

    asyncio.run(run())
    assert [row["profile"] for row in roster(tmp_path)] == ["p4"]


def test_a_cancelled_call_finishes_its_write_before_the_next(connection, stalled, tmp_path):
    async def run():
        first = asyncio.create_task(AuthorityConnection.bot_roster(connection, None, {"agents": [ROW]}))
        await _entered(stalled)
        second = asyncio.create_task(AuthorityConnection.bot_roster(connection, None, {"agents": []}))
        first.cancel()
        await _yield()
        assert not first.done() and not second.done()
        stalled.release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await second == {"count": 0}

    asyncio.run(run())
    assert roster(tmp_path) == []


def test_a_home_that_retires_while_a_call_waits_is_not_written(connection, stalled, tmp_path):
    async def run():
        first = asyncio.create_task(AuthorityConnection.bot_roster(connection, None, {"agents": []}))
        await _entered(stalled)
        second = asyncio.create_task(AuthorityConnection.bot_roster(connection, None, {"agents": [ROW]}))
        await _yield()
        connection.authority.retired = True
        stalled.release.set()
        await first
        with pytest.raises(AuthorityRefusal):
            await second

    asyncio.run(run())
    assert roster(tmp_path) == []


def test_refusals_reach_the_caller(connection):
    with pytest.raises(AuthorityRefusal, match="invalid_params"):
        asyncio.run(AuthorityConnection.bot_outbox(connection, None, {"nope": 1}))
    with pytest.raises(AuthorityRefusal, match="admission_conflict"):
        asyncio.run(AuthorityConnection.bot_reply(connection, None, {"id": "bad"}))
    assert asyncio.run(AuthorityConnection.bot_outbox(connection, None, {})) == {"envelopes": []}
