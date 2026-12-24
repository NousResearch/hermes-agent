"""publish_settled_info omits unchanged system_prompt on repeat turns without dropping changes or resets."""
from __future__ import annotations

from types import SimpleNamespace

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
