"""When ``webapp.host`` becomes assigned after the boot wait expired, the background rebind swaps
main's private fallback listener for the Webapp's own listener (#159606)."""
import asyncio
import errno
from types import SimpleNamespace

import pytest

from gateway import run_runtime_listener as rrl
from gateway.run_api import ListenerAddressError


class _FakeApi:
    """``start_gateway_api`` that refuses the specific-address bind until it has failed ``fails`` times."""

    ListenerAddressError = ListenerAddressError

    def __init__(self, fails):
        self.fails = fails
        self.calls = 0
        self.closed = []

    async def start_gateway_api(self, runner, *, host, port, webapp):
        self.calls += 1
        if self.calls <= self.fails:
            raise OSError(errno.EADDRNOTAVAIL, "Cannot assign requested address")
        return SimpleNamespace(api_origin=f"http://{host}:{port}")

    async def stop_gateway_api(self, handle):
        self.closed.append(handle)


def _runner():
    return SimpleNamespace(webapp_status={}, session_api=None, session_runtime_descriptor={},
                           _shutdown_event=None)


@pytest.fixture(autouse=True)
def _no_shutdown(monkeypatch):
    from gateway import run_common
    monkeypatch.setattr(run_common, "startup_should_abort", lambda _runner: False)


def test_an_address_that_appears_swaps_the_fallback_for_the_webapp(monkeypatch):
    api = _FakeApi(fails=2)
    runner = _runner()
    fallback = SimpleNamespace(api_origin="http://127.0.0.1:0")
    runner.session_api = fallback
    monkeypatch.setattr(rrl, "_WEBAPP_ADDRESS_REBIND_POLL_SECONDS", 0.01)

    async def scenario():
        await rrl._rebind_webapp_after_fallback(api, runner, host="100.64.7.10", port=9129,
                                                webapp=object(), fallback=fallback, seconds=5)

    asyncio.run(scenario())
    assert api.calls == 3
    assert api.closed == [fallback]
    assert runner.session_api is not fallback
    assert runner.session_api.api_origin == "http://100.64.7.10:9129"
    assert runner.webapp_status == {"state": "serving", "url": "http://127.0.0.1:9129", "reason": None,
                                    "address": "http://100.64.7.10:9129"}
    assert runner.session_runtime_descriptor["api_origin"] == "http://100.64.7.10:9129"


def test_an_address_that_never_appears_ends_the_retries_and_keeps_the_fallback(monkeypatch):
    api = _FakeApi(fails=10 ** 9)
    runner = _runner()
    fallback = SimpleNamespace(api_origin="http://127.0.0.1:0")
    runner.session_api = fallback
    monkeypatch.setattr(rrl, "_WEBAPP_ADDRESS_REBIND_POLL_SECONDS", 0.01)

    async def scenario():
        await rrl._rebind_webapp_after_fallback(api, runner, host="100.64.7.10", port=9129,
                                                webapp=object(), fallback=fallback, seconds=0.05)

    asyncio.run(scenario())
    assert api.closed == []
    assert runner.session_api is fallback


def test_a_loopback_companion_refusal_and_a_foreign_error_stop_the_retries_at_once():
    runner = _runner()
    fallback = SimpleNamespace(api_origin="http://127.0.0.1:0")

    class _CompanionRefused(_FakeApi):
        async def start_gateway_api(self, runner, *, host, port, webapp):
            self.calls += 1
            raise ListenerAddressError(f"{host}:{port}", OSError(errno.EADDRNOTAVAIL, "Cannot assign requested address"))

    class _Busy(_FakeApi):
        async def start_gateway_api(self, runner, *, host, port, webapp):
            self.calls += 1
            raise OSError(errno.EACCES, "Permission denied")

    async def run_one(api):
        await rrl._rebind_webapp_after_fallback(api, runner, host="100.64.7.10", port=9129,
                                                webapp=object(), fallback=fallback, seconds=5)

    refused = _CompanionRefused(0)
    asyncio.run(run_one(refused))
    assert refused.calls == 1
    assert refused.closed == []
    assert runner.session_api is None

    busy = _Busy(0)
    asyncio.run(run_one(busy))
    assert busy.calls == 1
    assert runner.session_api is None
