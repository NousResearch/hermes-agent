"""The 1 s hosted-room watcher must not build an owner scope for an already-installed service.

Building the scope reads each profile's .env and config; done on the event loop for every
served profile every second, that starved the gateway loop and the liveness watchdog killed it.
"""
import asyncio
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

import gateway.session_hosted_service as shs


def _run(authority, monkeypatch):
    entered = []

    @asynccontextmanager
    async def _scope(a):
        entered.append(a)
        yield

    @contextmanager
    def _sync_scope(a, **_kwargs):
        entered.append(a)
        yield

    monkeypatch.setattr(shs, 'async_owner_scope', _scope, raising=False)
    monkeypatch.setattr(shs, 'owner_scope', _sync_scope, raising=False)
    runner = SimpleNamespace(session_control_server=None)
    asyncio.run(shs._ensure_hosted_service(runner, authority))
    return entered


def test_installed_service_skips_owner_scope(monkeypatch):
    svc = SimpleNamespace(_transport_installed=True)
    assert _run(SimpleNamespace(hosted_room_service=svc), monkeypatch) == []


def test_uninstalled_service_still_enters_owner_scope(monkeypatch):
    installed = []
    monkeypatch.setattr('gateway.session_hosted_transport.install_hosted_transport',
                        lambda *a, **k: installed.append(1))
    svc = SimpleNamespace(_transport_installed=False, attest=None)
    authority = SimpleNamespace(hosted_room_service=svc)
    assert _run(authority, monkeypatch) == [authority]
    assert installed == [1] and svc._transport_installed is True
