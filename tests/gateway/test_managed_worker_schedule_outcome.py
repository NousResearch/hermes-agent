"""What a turn-end job card saved reaches the chat whose managed worker ran the turn.

The worker's agent had no status sink, so the line went only to the worker's log and the chat kept
listing every job as "Proposed". Real worker callback, wire codec, owner frame loop and authority.
"""
import asyncio
import io
import json
from types import SimpleNamespace

import pytest

from agent.managed_worker import encode_frame, read_frame
from agent.status_output import StatusOutputMixin
from gateway.config import Platform
from gateway.session_authority import LiveSession, SessionAuthority, admission_row
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.gateway.test_managed_turn_contract import assignment
from tests.gateway.test_managed_worker_route_key import _execute


class _Done(Exception):
    """The scripted worker has no more frames."""


def _worker_frames(frame, monkeypatch):
    """Every frame a worker for *frame* sends when its card settles amid unrelated status lines."""
    from tools.cronjob_turn_proposals import _Proposal, _tell_user
    sent = []
    built = _execute(frame, monkeypatch, sent=sent)
    sent.clear()
    agent = type("Agent", (StatusOutputMixin,), {"log_prefix": "", "_print_fn": staticmethod(lambda *a, **k: None)})()
    agent.status_callback = built["status_callback"]
    agent._emit_status("compacting")
    agent._emit_warning("a warning")
    _tell_user(agent, [("jobs_saved", [_Proposal({}, {"name": "Pay rent"})]),
                       ("jobs_left_out", [_Proposal({}, {"name": "Water plants"})])])
    return [read_frame(io.BytesIO(encode_frame({"type": kind, **payload}))) for kind, payload in sent]


@pytest.mark.parametrize("platform", [Platform.LOCAL, Platform.TELEGRAM])
def test_the_workers_own_viewer_is_told_what_the_card_saved(tmp_path, monkeypatch, platform):
    from gateway.session_managed_worker import _pump
    from hermes_cli.gateway_agent import _HANDLERS, GatewayAgent
    from tui_gateway.contracts.registry import EVENTS
    bootstrap, _ = assignment(tmp_path, monkeypatch)
    line = 'Saved: "Pay rent" \u00b7 Left out: "Water plants"'
    frames = _worker_frames(bootstrap, monkeypatch)
    assert frames == [{"type": "schedule_outcome", "text": line}]  # no other status leaves the worker

    # An owner that never asked rejects unknown frames, which would lose the turn: it is sent none.
    request = json.loads(bootstrap["policy"]["request_json"])
    del request["schedule_outcome_v1"]
    older = {**bootstrap, "policy": {**bootstrap["policy"], "request_json": json.dumps(request)}}
    assert _worker_frames(older, monkeypatch) == []

    db = open_persistence(profile_scope(home=tmp_path))
    try:
        epoch = db.runtime.begin_epoch(instance_id="owner")
        runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False))
        authority = SessionAuthority(runner, profile_id="owned", instance_id="owner", epoch=epoch,
                                     persistence=storage_handle(tmp_path))
        seen = {"s": [], "other": []}
        for sid, events in seen.items():
            seed_session(db, sid, "cli")
            live = authority.sessions[sid] = LiveSession(SimpleNamespace(platform=platform, user_id="human"), sid)
            live.event_stream.observers.add(events.append)
        db.admissions.admit(epoch=epoch, principal_id="human", session_id="s", request_id="r", payload={"text": "go"})
        row, ref = admission_row(db.admissions.claim(epoch=epoch, session_id="s")), SimpleNamespace(session_id="s")
        authority._stamp_claim(ref, authority.sessions["s"], row)
        seen["s"].clear()

        async def next_frame(_timeout, *, ack):
            if not frames:
                raise _Done
            return frames.pop(0)
        with pytest.raises(_Done):  # not AuthorityRefusal: the owner accepts the frame
            asyncio.run(_pump(authority, ref, row, SimpleNamespace(next_frame=next_frame), None, {"pid": 1}))
    finally:
        db.close()

    published = [(e["params"]["type"], e["params"]["payload"]) for e in seen["s"]]
    assert seen["other"] == []
    if platform != Platform.LOCAL:  # a messaging chat's typed answer already gets a reply
        assert published == []
        return
    assert [kind for kind, _ in published] == ["agent.print", "status.update"]
    for kind, payload in published:
        EVENTS[kind].payload.model_validate(payload)
    desktop = dict(published)["status.update"]
    assert (desktop["kind"], desktop["text"]) == ("schedule_outcome", line)
    printed = []  # the classic CLI draws agent.print and ignores status.update: one line, not two
    cli = SimpleNamespace(_emit_print=printed.append)
    for kind, payload in published:
        if kind in _HANDLERS:
            _HANDLERS[kind](cli, payload, None, None)
    assert printed == [line] and _HANDLERS["agent.print"] is GatewayAgent._on_print
