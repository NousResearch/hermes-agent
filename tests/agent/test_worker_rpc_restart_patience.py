"""A planned owner-gateway restart must not kill the worker at zero patience (t_62260c49).

Measured systemd gateway restarts take ~35-90 s (host hermes, 2026-12-12). During that gap the
store proxy used to raise ``OwnerUnavailable`` on the first not-ready discovery; it now polls for
a bounded budget first. The tests inject patience, sleep and clock, so the production budget runs
on a virtual clock and the file performs no real sleep at all (flake policy: no new non-zero
``time.sleep``).
"""
import json
import logging
import threading
from types import SimpleNamespace

import pytest


@pytest.fixture
def owner_server(monkeypatch):
    """A live owner WebSocket the worker can dial, with ticket/identify stubbed (same seams as
    test_worker_rpc_connection_reuse)."""
    from websockets.sync.server import serve
    from hermes_cli import gateway_client
    import hermes_cli.gateway_runtime_discovery as discovery

    state = SimpleNamespace(connections=0, requests=[])

    def handler(ws):
        state.connections += 1
        for raw in ws:
            request = json.loads(raw)
            state.requests.append(request['method'])
            ws.send(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': {'ok': True}}))

    with serve(handler, '127.0.0.1', 0, subprotocols=['hermes-gateway-v1']) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        state.endpoint = SimpleNamespace(api_origin=f'http://127.0.0.1:{server.socket.getsockname()[1]}',
                                         control_home=None)
        monkeypatch.setattr(discovery, 'query_identify', lambda home, timeout: {'pid': -1})
        monkeypatch.setattr(gateway_client, '_session_ticket', lambda home, endpoint, purpose: 'ticket')
        try:
            yield state
        finally:
            server.shutdown()


class _Restart:
    """Scripted discovery over a virtual clock: each injected sleep advances the injected
    monotonic by the requested seconds instead of waiting on the wall clock."""

    def __init__(self, endpoint, down_states=('absent', 'starting'), ready=True):
        # Verdict sequence: the restart gap (the down states), then ready forever after — or,
        # with ready=False, the last down state repeats: the owner never comes back.
        self.verdicts = [SimpleNamespace(state=state, endpoint=None) for state in down_states]
        if ready:
            self.verdicts.append(SimpleNamespace(state='ready', endpoint=endpoint))
        self.calls = 0
        self.slept = []
        self.now = 1000.0

    def discover(self, home, timeout):
        self.calls += 1
        return self.verdicts[min(self.calls - 1, len(self.verdicts) - 1)]

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def monotonic(self):
        return self.now


def _patience_seconds():
    from agent import runtime_session_store
    return runtime_session_store._OWNER_RECONNECT_PATIENCE_SECONDS


def test_a_restart_within_the_budget_stalls_then_connects(owner_server, tmp_path, monkeypatch, caplog):
    """not-ready -> not-ready -> ready returns a live connection: the 2026-12-12 death class
    becomes a brief stall instead of a crashed run."""
    from agent.runtime_session_store import WorkerRPC
    restart = _Restart(owner_server.endpoint)
    monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint', restart.discover)
    rpc = WorkerRPC(tmp_path, sleep=restart.sleep, monotonic=restart.monotonic)

    caplog.set_level(logging.WARNING, logger='agent.runtime_session_store')
    assert rpc('worker.persist') == {'ok': True}
    # The wait ends the moment discovery is ready: two down polls, then the connect.
    assert restart.calls == 3 and len(restart.slept) == 2
    assert owner_server.connections == 1 and owner_server.requests == ['worker.persist']
    # The stall is visible at WARNING: tonight's class died silently into a disk-blaming message.
    waited = [r.getMessage() for r in caplog.records
              if r.name == 'agent.runtime_session_store' and r.levelno == logging.WARNING]
    assert len(waited) == 1
    assert 'owner connection waited' in waited[0] and 'journaled writes replayed' in waited[0]


def test_a_restarted_within_the_budget_call_never_sleeps_on_the_wall_clock(owner_server, tmp_path, monkeypatch):
    """The full production budget runs virtually: the call returns in real time well under the
    restart it is surviving, proving the patience loop adds no real sleep when polls are cheap."""
    import time
    from agent.runtime_session_store import WorkerRPC
    restart = _Restart(owner_server.endpoint)
    monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint', restart.discover)
    rpc = WorkerRPC(tmp_path, sleep=restart.sleep, monotonic=restart.monotonic)
    started = time.monotonic()
    assert rpc('worker.persist') == {'ok': True}
    assert time.monotonic() - started < 5


def test_an_owner_that_never_returns_still_dies_with_the_wire_loss_marker(owner_server, tmp_path, monkeypatch, caplog):
    """Discovery never leaves down-state inside the budget: OwnerUnavailable still raised, with
    the same taxonomy (dispatcher forgives it, requeue semantics untouched), but only after the
    full patience budget was spent polling."""
    from agent.runtime_session_store import OwnerUnavailable, WorkerRPC
    from hermes_cli.owner_wire_loss import is_owner_wire_loss
    restart = _Restart(owner_server.endpoint, down_states=('absent',), ready=False)
    monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint', restart.discover)
    rpc = WorkerRPC(tmp_path, sleep=restart.sleep, monotonic=restart.monotonic)

    caplog.set_level(logging.WARNING, logger='agent.runtime_session_store')
    with pytest.raises(OwnerUnavailable) as raised:
        rpc('worker.persist')
    assert str(raised.value) == 'owner_unavailable' and is_owner_wire_loss(raised.value)
    patience = _patience_seconds()
    elapsed = restart.now - 1000.0
    # The budget was spent, not skipped: one discovery per sleep, then the final one that raises.
    assert elapsed == pytest.approx(patience) and restart.calls == len(restart.slept) + 1 > 2
    assert owner_server.connections == 0
    assert not [r.getMessage() for r in caplog.records if 'owner connection waited' in r.getMessage()]


def test_draining_owner_with_a_kept_endpoint_connects_without_waiting(owner_server, tmp_path, monkeypatch):
    """No regression to the existing handoff arm: a draining discovery over the endpoint this RPC
    already holds connects immediately — zero sleeps, no patience consumed."""
    from agent.runtime_session_store import WorkerRPC
    restart = _Restart(owner_server.endpoint, down_states=())
    monkeypatch.setattr('hermes_cli.gateway_runtime.discover_gateway_endpoint', restart.discover)
    rpc = WorkerRPC(tmp_path, sleep=restart.sleep, monotonic=restart.monotonic)
    assert rpc('worker.persist') == {'ok': True}
    # The idle link goes; the owner is now draining and publishes no endpoint of its own.
    rpc.close()
    # The repeat verdict becomes draining forever after: only the kept endpoint can answer.
    restart.verdicts.append(SimpleNamespace(state='draining', endpoint=None))
    assert rpc('worker.persist') == {'ok': True}
    assert restart.slept == [] and restart.calls == 2
    assert owner_server.connections == 2
