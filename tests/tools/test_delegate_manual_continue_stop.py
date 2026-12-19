"""A stop wins over the parent's own continue of a stopped child, wherever it lands.

``delegate_task(action='continue')`` claims the child's durable row, rebuilds the child and dispatches it.
A stop between the claim and the child's registration finds nothing live to interrupt: it is recorded on
the claimed row, and the run-start write must honour it (the child never runs, the row ends ``stopped``).
A stop whose registry lookup missed while the child was attaching must reach the child once it is
registered, instead of reporting "no live subagent". A continue whose run record could not be written
cannot see a stop, so it does not run either. The child stays continuable on purpose afterwards.
"""
import pytest
import json
import threading
from unittest.mock import patch

from tests.tools.test_delegate_auto_resume import _enable, _settled
from tests.tools.test_delegate_auto_resume_parent_wins import _limited_child
from tests.tools.test_delegate_continue import _parent, _ScriptedModel
from tests.tools.test_delegate_resumable import _db_rows


def _continue(parent, sid):
    from agent.subagents.spawn import delegate_task
    return json.loads(delegate_task(action='continue', subagent_id=sid, message='finish the parser',
                                    background=True, parent_agent=parent))


def test_a_stop_during_the_continue_claim_keeps_the_child_from_running(tmp_path):
    import agent.subagents.resumable as dr
    from agent.subagents.spawn import delegate_task
    _enable()
    parent = _parent()
    sid, _first = _limited_child(tmp_path, parent)
    real_hold, stops = dr.hold_claim, []

    def hold_then_stop(child, parent_agent, s, record):
        real_hold(child, parent_agent, s, record)
        stops.append(json.loads(delegate_task(action='stop', subagent_id=s, parent_agent=parent)))

    model = _ScriptedModel()
    with patch.object(dr, 'hold_claim', hold_then_stop), patch('run_agent.AIAgent', side_effect=model):
        out = _continue(parent, sid)
        assert out.get('status') == 'dispatched', out
        done = _settled(out['delegation_id'])
    assert model.turns == [], "the recorded stop was lost: the continued child ran"
    assert stops and stops[0]['status'] == 'stop_recorded', stops
    assert 'stop it again' not in stops[0]['note']
    state, pinned, record = _db_rows(parent)[sid]
    assert state == 'stopped' and not pinned, (state, record.get('auto_note'))
    assert 'auto_cancel' not in record and 'auto_claim' not in record
    assert [r['status'] for r in done['results']] == ['interrupted']  # one terminal outcome for the continue


@pytest.mark.parametrize("stopped", [None, "claimed", "registered"])
def test_a_continue_whose_run_record_was_refused_never_runs(tmp_path, stopped):
    import agent.subagents.resumable as dr
    from agent.subagents.spawn import delegate_task
    _enable()
    parent = _parent()
    sid, _first = _limited_child(tmp_path, parent)
    state_before = _db_rows(parent)[sid][0]
    real_hold = dr.hold_claim

    def hold_then_stop(child, parent_agent, s, record):
        real_hold(child, parent_agent, s, record)
        if stopped == "claimed":
            delegate_task(action='stop', subagent_id=s, parent_agent=parent)

    real_write = dr._write

    def refuse_run_start(target, fn, **kwargs):  # the run-start transaction fails (a busy or failing store)
        if fn.__qualname__ != 'record_start.<locals>._do':
            return real_write(target, fn, **kwargs)
        if stopped == "registered":
            delegate_task(action='stop', subagent_id=sid, parent_agent=parent)
        return None

    model = _ScriptedModel()
    with patch.object(dr, 'hold_claim', hold_then_stop), patch.object(dr, '_write', refuse_run_start), \
            patch('run_agent.AIAgent', side_effect=model):
        out = _continue(parent, sid)
        done = _settled(out['delegation_id'])
    assert model.turns == [], "a continue whose stop could not be checked ran"
    (only,) = done['results']  # one terminal outcome for the continue
    assert only['status'] == 'error' and 'could not be written' in only['error'], only
    state, _pinned, _record = _db_rows(parent)[sid]
    assert state == ('stopped' if stopped else state_before)  # claim handed back; a recorded stop still wins

    # A later deliberate continue is still available and runs.
    with patch('run_agent.AIAgent', side_effect=model):
        again = _continue(parent, sid)
        assert again.get('status') == 'dispatched', again
        _settled(again['delegation_id'])
    assert model.turns, "the child could not be continued again"


def test_a_stop_that_missed_the_attaching_child_reaches_it(tmp_path):
    import agent.subagents.auto_resume as ar
    import agent.subagents.resumable as dr
    from agent.subagents import registry
    from agent.subagents.spawn import delegate_task
    from tests.waiting import wait_until
    _enable()
    parent = _parent()
    sid, _first = _limited_child(tmp_path, parent)
    real_hold, real_dismiss, stops = dr.hold_claim, ar.dismiss, []

    def attached():
        with registry._active_subagents_lock:
            live = sid in registry._active_subagents
        return live and _db_rows(parent)[sid][0] == 'running'

    def dismiss_after_attach(parent_agent, s):
        # The registry lookup already missed; the row is read only once the child has attached and
        # written its run record, so the row no longer answers for it.
        wait_until(attached, timeout=10, what='the continued child attaching')
        return real_dismiss(parent_agent, s)

    def hold_then_stop(child, parent_agent, s, record):
        real_hold(child, parent_agent, s, record)
        stopper = threading.Thread(target=lambda: stops.append(json.loads(
            delegate_task(action='stop', subagent_id=s, parent_agent=parent))), daemon=True)
        stopper.start()
        threads.append(stopper)

    threads = []
    model = _UntilStopped()
    with patch.object(dr, 'hold_claim', hold_then_stop), patch.object(ar, 'dismiss', dismiss_after_attach), \
            patch('run_agent.AIAgent', side_effect=model):
        out = _continue(parent, sid)
        assert out.get('status') == 'dispatched', out
        _settled(out['delegation_id'])
        threads[0].join(10)
    assert stops and stops[0].get('status') == 'interrupt_requested', stops
    assert model.stopped_before_finishing


class _UntilStopped(_ScriptedModel):
    """The continued child runs until the parent's stop reaches it (or a bounded wait passes)."""

    stopped_before_finishing = False

    def __call__(self, **kw):
        from tests.waiting import wait_until
        child = super().__call__(**kw)
        finish = child.run_conversation.side_effect

        def run_conversation(user_message, conversation_history=None, **rest):
            if conversation_history:  # the continued run, not the first spawn
                try:
                    wait_until(lambda: child._delegate_stop_requested is True, timeout=5)
                    self.stopped_before_finishing = True
                except AssertionError:
                    pass
            return finish(user_message, conversation_history=conversation_history, **rest)

        child.run_conversation.side_effect = run_conversation
        return child


def _ui_stop_frame(server, ui_session, sid):
    """The ``subagent.interrupt`` frame Desktop / the CLI dock / the TUI send, on the session's own transport."""
    frames = []
    transport = server._sessions[ui_session]["transport"]
    transport.write = lambda frame: frames.append(frame) or True
    resp = server.dispatch({"id": 1, "method": "subagent.interrupt",
                            "params": {"session_id": ui_session, "subagent_id": sid}}, transport=transport)
    if resp is None:
        from tests.waiting import wait_until
        wait_until(lambda: frames, timeout=10, what="subagent.interrupt response")
    return resp or frames[-1]


def _ui_stop(server, ui_session, sid):
    from types import SimpleNamespace
    return SimpleNamespace(**_ui_stop_frame(server, ui_session, sid)["result"])


def test_the_ui_stop_rpc_records_a_stop_on_this_sessions_unstarted_continue(tmp_path, monkeypatch):
    """Desktop / CLI dock / TUI Stop (``subagent.interrupt``) between the parent's continue claim and the child's
    registration: only the owning session's stop is recorded on the claim; a stop on the same child from another
    chat, or on a row no continue holds, changes nothing."""
    import agent.subagents.resumable as dr
    from types import SimpleNamespace
    from tui_gateway import server
    _enable()
    parent = _parent()
    sid, _first = _limited_child(tmp_path, parent)
    monkeypatch.setattr(server, "_sessions", {
        "ui-owner": {"session_key": "parent", "history": [], "transport": SimpleNamespace(), "agent": parent},
        "other-ui": {"session_key": "other", "history": [], "transport": SimpleNamespace(),
                     "agent": _parent(session_id="other-chat")}})
    before = _db_rows(parent)[sid][0]
    assert not _ui_stop(server, "ui-owner", sid).found  # waiting, not claimed by a continue: untouched
    assert _db_rows(parent)[sid][0] == before
    record, err = dr.claim(parent, sid)  # the parent's own continue, before its child is built or registered
    assert record is not None, err
    assert not _ui_stop(server, "other-ui", sid).found  # another chat's Stop
    assert "auto_cancel" not in _db_rows(parent)[sid][2]
    assert _ui_stop(server, "ui-owner", sid).found
    state, _pinned, stored = _db_rows(parent)[sid]
    assert state == "claimed" and stored.get("auto_cancel"), stored
    dr.release(parent, sid, record)  # the continue gives up: the recorded stop wins over handing it back
    assert _db_rows(parent)[sid][0] == "stopped"


@pytest.mark.parametrize("committed", [False, True])
def test_stop_distinguishes_unconfirmed_write_from_missing_child(tmp_path, monkeypatch, committed):
    import asyncio
    from types import SimpleNamespace
    from agent.subagents import resumable
    from agent.subagents.spawn import delegate_task
    from gateway import session_ancillary as rpc
    from persistence.core.errors import AuthorityRefusal
    from persistence.sqlite.authority.subagents import SubagentLedgerVerbs
    from tui_gateway import server

    _enable()
    parent = _parent()
    sid, _ = _limited_child(tmp_path, parent)
    record, err = resumable.claim(parent, sid)
    assert record is not None, err
    owner = {"session_key": "parent", "history": [], "transport": SimpleNamespace(), "agent": parent}
    monkeypatch.setattr(server, "_sessions", {"ui-owner": owner})
    live = SimpleNamespace(event_stream=SimpleNamespace(lock=threading.Lock()))
    connection = SimpleNamespace(authority=SimpleNamespace(sessions={"ui-owner": live}))
    ref = SimpleNamespace(session_id="ui-owner")
    params = {"session_id": ref.session_id, "subagent_id": sid}
    monkeypatch.setattr(rpc, "authorize", lambda *a: None)
    monkeypatch.setattr(rpc, "physical_target", lambda *a: "parent")
    monkeypatch.setattr(rpc, "_require_current_route", lambda *a, **kw: None)
    monkeypatch.setattr(rpc, "_owner_objects", lambda *a: (parent, []))
    persist_stop = SubagentLedgerVerbs.dismiss_subagent

    def lose_ack(ledger, **kwargs):
        if committed:
            persist_stop(ledger, **kwargs)
        raise OSError("Stop write not acknowledged")

    with patch("persistence_assembly.open_persistence", side_effect=FileNotFoundError):
        from agent.subagents.auto_resume import dismiss
        assert dismiss(parent, sid, claimed_only=True) is None
    with patch.object(SubagentLedgerVerbs, "dismiss_subagent", lose_ack):
        frame = _ui_stop_frame(server, "ui-owner", sid)
        assert frame["error"]["message"] == "storage_unavailable"
        with pytest.raises(AuthorityRefusal) as failure:
            asyncio.run(rpc.subagent_control(connection, ref, params, steer=False))
        assert failure.value.reason == "storage_unavailable"
        result = json.loads(delegate_task(action="stop", subagent_id=sid, parent_agent=parent))
        assert "Could not confirm Stop" in result["error"]
    assert bool(_db_rows(parent)[sid][2].get("auto_cancel")) is committed
    assert _ui_stop(server, "ui-owner", sid).found
    resumable.release(parent, sid, record)
    assert _db_rows(parent)[sid][0] == "stopped"
