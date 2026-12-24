"""publish_settled_info omits unchanged system_prompt on repeat turns without dropping changes or resets."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from gateway.session_contract import SessionRef
from gateway.session_controls import AuthorityConnection, Platform
from tests.gateway.test_session_create_tier_cwd import _owner
from gateway import session_local, session_local_inventory as sli, session_policy
from gateway.session_cli_turn import cli_turn_scope
from gateway.session_events import SessionEvents


def _harness(monkeypatch, *, prompt_box: dict[str, object], publish_result: list[bool]):
    stream = SessionEvents()
    live = SimpleNamespace(route="r", source="local", event_stream=stream)
    authority = SimpleNamespace(profile_id="default", sessions={"s1": live}, runner=None)
    emitted: list[dict] = []

    def _publish(event_type: str, payload: dict):
        assert event_type == "session.info"
        if publish_result[0]:
            emitted.append(dict(payload))
        return publish_result[0]

    turn = SimpleNamespace(
        _ctx=SimpleNamespace(inbound_message_id="adm-1"),
        _approval_owner=(authority, "s1", 1),
        _runner=SimpleNamespace(),
        _publish_execution=_publish,
    )
    monkeypatch.setattr(sli, "agent_inventory", lambda _agent: {"system_prompt": prompt_box["value"], "tools": {}})
    monkeypatch.setattr(session_local, "local_session_info", lambda _auth, _ref: {"model": "m1"})
    monkeypatch.setattr(session_policy, "policy_for_source", lambda *_a, **_k: None)
    return turn, stream, emitted


def test_publish_settled_info_omits_unchanged_and_reemits_on_change(monkeypatch):
    prompt_box: dict[str, object] = {"value": "A" * 20000}
    turn, _stream, emitted = _harness(monkeypatch, prompt_box=prompt_box, publish_result=[True])

    sli.publish_settled_info(turn, object())
    sli.publish_settled_info(turn, object())
    prompt_box["value"] = "B" * 20000
    sli.publish_settled_info(turn, object())

    assert len(emitted) == 3
    assert emitted[0]["system_prompt"] == "A" * 20000
    assert "system_prompt" not in emitted[1]
    assert emitted[1]["model"] == "m1"
    assert emitted[2]["system_prompt"] == "B" * 20000


def test_publish_settled_info_resets_digest_on_one_turn_and_non_string_and_stale_drop(monkeypatch):
    prompt_box: dict[str, object] = {"value": "PROMPT-1"}
    publish_ok = [False]
    turn, _stream, emitted = _harness(monkeypatch, prompt_box=prompt_box, publish_result=publish_ok)

    # Dropped stale turn must NOT latch the digest.
    sli.publish_settled_info(turn, object())
    assert emitted == []

    publish_ok[0] = True
    sli.publish_settled_info(turn, object())
    assert emitted[-1]["system_prompt"] == "PROMPT-1"

    # one_turn evicts the cached agent, so it emits and resets the digest for the following turn.
    with cli_turn_scope("adm-1", {"model_override": {"model": "once-m", "provider": "nous"}}):
        sli.publish_settled_info(turn, object())
    assert emitted[-1]["system_prompt"] == "PROMPT-1"
    sli.publish_settled_info(turn, object())
    assert emitted[-1]["system_prompt"] == "PROMPT-1"

    # Non-string value resets digest so switching back to PROMPT-1 re-emits it.
    prompt_box["value"] = None
    sli.publish_settled_info(turn, object())
    assert emitted[-1]["system_prompt"] is None
    prompt_box["value"] = "PROMPT-1"
    sli.publish_settled_info(turn, object())
    assert emitted[-1]["system_prompt"] == "PROMPT-1"


@pytest.mark.asyncio
async def test_resume_after_eviction_gets_same_prompt_on_next_turn(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store, runner, authority, owner = _owner(tmp_path / "owner", monkeypatch, {"model": {"default": "m"}})
    viewer = AuthorityConnection(authority, object(), {"user_id": "human"})
    try:
        created = await owner.dispatch({"id": "c", "method": "session.create", "params": {
            "request_id": "c", "source": "gui", "cwd": str(tmp_path), "toolsets": [],
        }})
        sid = created["result"]["session_id"]
        stream = authority.sessions[sid].event_stream
        frames = []
        stream.observers.add(frames.append)
        authority.executing[sid] = 1
        turn = SimpleNamespace(_approval_owner=(authority, sid, 1), _runner=runner,
                               _publish_execution=lambda kind, data: authority.publish_execution(sid, 1, kind, data))
        prompt = "saved prompt" * 1000
        agent = SimpleNamespace(model="m", provider="custom", tools=[], _cached_system_prompt=prompt)
        runner._cached_agent_for = lambda route: agent
        sli.publish_settled_info(turn, agent)
        assert frames[-1]["params"]["payload"]["system_prompt"] == prompt
        assert (await sli.snapshot_info(authority, SessionRef(authority.profile_id, sid)))["system_prompt"] == prompt
        sli.publish_settled_info(turn, agent)
        assert "system_prompt" not in frames[-1]["params"]["payload"]
        del authority.executing[sid]
        agent = None
        resume = await viewer.dispatch({"id": "r", "method": "session.resume", "params": {"session_id": sid}})
        info = resume["result"]["info"]
        agent = SimpleNamespace(model="m", provider="custom", tools=[], _cached_system_prompt=prompt)
        authority.executing[sid] = 2
        turn._approval_owner = (authority, sid, 2)
        turn._publish_execution = lambda kind, data: authority.publish_execution(sid, 2, kind, data)
        sli.publish_settled_info(turn, agent)
        assert frames[-1]["params"]["type"] == "session.info"
        assert {**info, **frames[-1]["params"]["payload"]}.get("system_prompt") == prompt
        # Repeat unchanged turn omits again once every viewer has seen it.
        sli.publish_settled_info(turn, agent)
        assert "system_prompt" not in frames[-1]["params"]["payload"]
        # Empty cached prompt mid-refresh (agent warm, _cached_system_prompt == '') also resets the digest.
        agent._cached_system_prompt = ""
        await sli.snapshot_info(authority, SessionRef(authority.profile_id, sid))
        agent._cached_system_prompt = prompt
        sli.publish_settled_info(turn, agent)
        assert frames[-1]["params"]["payload"].get("system_prompt") == prompt
        # Non-local resume (no snapshot_info) also resets the digest.
        live = authority.sessions[sid]
        orig_source = live.source
        try:
            live.source = SimpleNamespace(platform=Platform.TELEGRAM)
            await viewer._resume_local_info(SessionRef(authority.profile_id, sid), live, None, live_reconnect=False)
        finally:
            live.source = orig_source
        sli.publish_settled_info(turn, agent)
        assert frames[-1]["params"]["payload"].get("system_prompt") == prompt
    finally:
        await viewer.close()
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_short_id", [True, False])
@pytest.mark.parametrize("event_first", [True, False])
async def test_resume_ordering_short_and_full_id_matches_main(tmp_path, monkeypatch, use_short_id: bool, event_first: bool):
    """Short-ID resume with event-B beating reply still recovers B on next turn (matching main)."""
    import asyncio
    from gateway import session_controls as sc_mod

    monkeypatch.chdir(tmp_path)
    store, runner, authority, owner = _owner(tmp_path / "owner", monkeypatch, {"model": {"default": "m"}})
    viewer = AuthorityConnection(authority, object(), {"user_id": "human"})
    try:
        created = await owner.dispatch({"id": "c", "method": "session.create", "params": {
            "request_id": "c", "source": "gui", "cwd": str(tmp_path), "toolsets": [],
        }})
        sid = created["result"]["session_id"]
        assert sid.startswith("local-") and len(sid) >= len("local-") + 16
        req_id = sid[:len("local-") + 16] if use_short_id else sid
        stream = authority.sessions[sid].event_stream
        frames: list[dict] = []
        stream.observers.add(frames.append)
        prompt_a, prompt_b = "prompt-A " * 400, "prompt-B " * 400
        agent = SimpleNamespace(model="m", provider="custom", tools=[], _cached_system_prompt=prompt_a)
        runner._cached_agent_for = lambda route: agent
        authority.executing[sid] = 1
        turn = SimpleNamespace(_approval_owner=(authority, sid, 1), _runner=runner,
                               _publish_execution=lambda kind, data: authority.publish_execution(sid, 1, kind, data))
        # Turn 1 settles with A.
        sli.publish_settled_info(turn, agent)
        gen_before = stream.prompt_digest_generation

        def _publish_b() -> None:
            agent._cached_system_prompt = prompt_b
            sli.publish_settled_info(turn, agent)

        # Simulate an older TUI: holds exact-ID events during resume, drops mismatched short-ID prefix.
        tui_prompt = {"value": "prev-chat"}
        buffered: list[dict] = []
        in_flight = [True]

        def _deliver(frame: dict) -> None:
            ev_sid = frame["params"]["session_id"]
            payload = frame["params"]["payload"]
            if in_flight[0]:
                if ev_sid == req_id:
                    buffered.append(payload)
                return  # short-ID event-first: older TUI discards full-ID frame while req_id is in flight
            if "system_prompt" in payload:
                tui_prompt["value"] = payload["system_prompt"]

        orig_transcript = sc_mod._resume_transcript
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _gated_transcript(*a, **k):
            res = await orig_transcript(*a, **k)
            if event_first:
                entered.set()
                await release.wait()
            return res

        monkeypatch.setattr(sc_mod, "_resume_transcript", _gated_transcript)
        start_idx = len(frames)
        resume_task = asyncio.create_task(viewer.dispatch({"id": "r", "method": "session.resume", "params": {"session_id": req_id}}))
        if event_first:
            await entered.wait()
            _publish_b()
            for f in frames[start_idx:]:
                _deliver(f)
            start_idx = len(frames)
            release.set()
        reply = await resume_task
        assert reply["result"]["session_id"] == sid
        assert stream.last_settled_prompt_digest is None
        assert stream.prompt_digest_generation > gen_before
        in_flight[0] = False
        reply_sp = (reply["result"].get("info") or {}).get("system_prompt")
        if reply_sp is not None:
            tui_prompt["value"] = reply_sp
        for payload in buffered:
            if "system_prompt" in payload:
                tui_prompt["value"] = payload["system_prompt"]
        if not event_first:
            _publish_b()
            for f in frames[start_idx:]:
                _deliver(f)
            start_idx = len(frames)
        # Next settled turn with B: after event_first, resume reset forces B to be resent so an
        # older TUI that dropped the pre-reply full-ID event recovers B; after reply_first, B was
        # already sent post-resume so the repeat omits it. Both match main's final TUI prompt B.
        sli.publish_settled_info(turn, agent)
        for f in frames[start_idx:]:
            _deliver(f)
        assert tui_prompt["value"] == prompt_b, f"stale prompt for short={use_short_id} event_first={event_first}"
        if event_first:
            assert frames[-1]["params"]["payload"].get("system_prompt") == prompt_b
        else:
            assert "system_prompt" not in frames[-1]["params"]["payload"]
    finally:
        await viewer.close()
        await owner.close()
        store.close_all_db_handles()


def test_resume_cannot_slip_between_digest_decision_and_publish(monkeypatch):
    """Holding stream.lock across decision + publish + latch keeps concurrent resets atomic."""
    import threading

    turn, stream, emitted = _harness(monkeypatch, prompt_box={"value": "PROMPT-X"}, publish_result=[True])
    in_publish = threading.Event()
    resume_started = threading.Event()
    allow_publish_finish = threading.Event()
    resume_done = threading.Event()
    real_publish = turn._publish_execution

    def _publish(kind, payload):
        in_publish.set()
        if not allow_publish_finish.is_set():
            resume_started.wait(timeout=2.0)
            allow_publish_finish.wait(timeout=2.0)
        return real_publish(kind, payload)

    turn._publish_execution = _publish

    # Prime digest.
    allow_publish_finish.set()
    sli.publish_settled_info(turn, object())
    assert emitted[-1].get("system_prompt") == "PROMPT-X"

    # Start second publish (would omit); attempt a concurrent resume reset while paused inside _publish.
    in_publish.clear()
    allow_publish_finish.clear()

    def _resume_reset():
        in_publish.wait(timeout=2.0)
        resume_started.set()
        with stream.lock:
            stream.last_settled_prompt_digest = None
            stream.prompt_digest_generation += 1
        resume_done.set()

    t_pub = threading.Thread(target=sli.publish_settled_info, args=(turn, object()))
    t_res = threading.Thread(target=_resume_reset)
    t_pub.start()
    t_res.start()
    assert resume_started.wait(timeout=2.0)
    # Give _resume_reset a moment; it must remain blocked on stream.lock until publish finishes.
    assert not resume_done.wait(timeout=0.05), "resume reset slipped between decision and publish"
    allow_publish_finish.set()
    t_pub.join(timeout=2.0)
    t_res.join(timeout=2.0)
    assert resume_done.is_set()
    assert stream.last_settled_prompt_digest is None
    # Next publish after the completed reset includes PROMPT-X.
    sli.publish_settled_info(turn, object())
    assert emitted[-1].get("system_prompt") == "PROMPT-X"
