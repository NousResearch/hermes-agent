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
