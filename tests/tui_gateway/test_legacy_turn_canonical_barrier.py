"""Standalone ``serve`` (no session authority) must not run a legacy turn past the gateway's
durable ledger: an ``unknown`` admission is never replayed, queued input runs in FIFO order."""

import contextlib
import threading
import types

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_session
from tui_gateway import server


class _InlineThread:
    def __init__(self, target, **_kwargs):
        self.target = target

    def start(self):
        self.target()


def _threading_shim_with_inline_run_threads():
    """The ``threading`` namespace with ONLY ``Thread`` swapped for
    :class:`_InlineThread`; every other attribute stays the real thing.

    ``prompt.submit``'s dispatch thread is a gateway-owned RAW spawn
    (``methods_prompt`` ``run_thread = threading.Thread(...)``) with no seam to
    scope through, and the RPC handler bodies live in split modules rebound to
    ``server``'s globals by ``method_ctx.bind_module`` — so installing the shim
    as the ``threading`` NAME inside ``tui_gateway.server`` inlines exactly the
    gateway-owned spawns. The SHARED ``threading`` module is never touched:
    logging's ``QueueListener.start()`` keeps a real Thread — the global
    ``server.threading.Thread`` hijack this replaces ran telemetry's forever
    dequeue loop on the test's main thread (t_b38f0229 knob-on hang, hit this
    file live at rc=124 in the t_17050a28 base census).
    """
    return types.SimpleNamespace(**{**vars(threading), "Thread": _InlineThread})


@pytest.mark.parametrize("ledger", ["unknown", "queued"])
def test_legacy_submit_refuses_while_canonical_ledger_holds_work(monkeypatch, tmp_path, ledger):
    db = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(server, "_get_db", lambda: db)
    for name in ("_schedule_agent_build", "_schedule_session_cap_enforcement", "_register_session_cwd",
                 "_start_agent_build"):
        monkeypatch.setattr(server, name, lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_restart_completed_failed_agent_build", lambda *_a: False)
    turns = []
    monkeypatch.setattr(server, "_run_after_agent_ready", lambda *a: turns.append(a[1]))
    monkeypatch.setattr(server, "threading", _threading_shim_with_inline_run_threads())
    # Hermetic telemetry knob: the deployed gateway env exports
    # HERMES_PERF_TELEMETRY=1 and every kanban worker shell inherits it, so
    # "offline" must be a fixture guarantee, not runner luck (t_b38f0229 pin).
    import perf_telemetry

    monkeypatch.setattr(perf_telemetry, "ENABLED", False)
    created = server.handle_request({"id": "c", "method": "session.create", "params": {"source": "desktop"}})
    sid, key = created["result"]["session_id"], created["result"]["stored_session_id"]
    seed_session(db, key, "cli")
    first = db.runtime.begin_epoch(instance_id="gateway-1")
    db.admissions.admit(epoch=first, principal_id="owner", session_id=key, request_id="r1",
                        payload={"text": "lost?"})
    epoch = first
    if ledger == "unknown":
        db.admissions.claim(epoch=first, session_id=key)
        epoch = db.runtime.begin_epoch(instance_id="gateway-2")
        db.admissions.recover(epoch=epoch)

    def submit():
        return server.handle_request({"id": "p", "method": "prompt.submit", "params": {"session_id": sid, "text": "hi"}})

    try:
        refused = submit()
        assert refused["error"]["code"] == 4090, refused
        assert refused["error"]["data"] == {"reason": "SESSION_NOT_OWNED"}
        assert turns == [] and conversation(db, key) == []
        if ledger == "unknown":
            # Once the operator discards the lost turn through the gateway the barrier lifts.
            (row,) = db.admissions.list(session_id=key)
            db.admissions.resolve_unknown(epoch=epoch, admission_id=row.admission_id, generation=row.generation)
            assert submit()["result"]["status"] == "streaming"
            assert turns == [sid]
    finally:
        server._sessions.pop(sid, None)
        db.close()


def test_ledger_read_failure_refuses_as_coordination_unavailable(monkeypatch):
    """A store failure reading the ledger refuses the turn rather than running it past unknown work."""
    from hermes_cli.active_sessions import SESSION_COORDINATION_UNAVAILABLE
    from persistence.core.errors import TransientStoreError

    def _failing(_key):
        raise TransientStoreError("disk I/O error")

    handle = types.SimpleNamespace(runtime=types.SimpleNamespace(pending_ledger_status=_failing))
    monkeypatch.setattr(server, "_session_db", lambda _session: contextlib.nullcontext(object()))
    monkeypatch.setattr(server, "_persistence_for", lambda _db: contextlib.nullcontext(handle))
    refusal = server._canonical_ledger_refusal({"session_key": "stored"})
    assert refusal is not None and refusal.reason == SESSION_COORDINATION_UNAVAILABLE
