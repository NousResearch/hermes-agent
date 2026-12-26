"""``message_agent(new_session=...)``: the sender asks the teammate's authority to run the hand-off
in a NEW session of its own instead of its Bot Chat.

Sender side only: the request travels to the owner's ``bot_relay.deliver`` door as ``new_session``
(never with a pinned Bot Chat id), is pinned in the runner's intent so every replay asks for the same
destination, and the ack names the session the owner opened. Local teammates only. The schema tells
the agent to ask its user which destination they want when they did not say. The owner side is
``tests/gateway/test_bot_dm_new_session.py``.
"""

import json
from pathlib import Path

from bots import dm_delivery as bot_mode_dm
from tests.tools.test_bot_mode_dm import (
    _FakeAgent, _canonical_target, _capture_spawn, _managed_home, _runner_parts)
from tools.message_agent_tool import message_agent_tool, message_agent_tool_schema


class _OpensASession:
    """Wraps the fake door: a ``new_session`` delivery lands in a fresh chat the owner titles."""

    def __init__(self, authority):
        self.authority = authority

    def __call__(self, home, params):
        answer = self.authority(home, params)
        if params.get("new_session"):
            answer = {**answer, "session_id": "local-new", "session_title": params["new_session"]}
        return answer


def _setup(tmp_path, monkeypatch):
    calls = _capture_spawn(monkeypatch)
    home = _managed_home(tmp_path, teammates=("researcher",))
    authority = _canonical_target(monkeypatch, home / "profiles" / "researcher")
    from bots import live_delivery as live
    monkeypatch.setattr(live, "authority_delivery", _OpensASession(authority))
    monkeypatch.setattr(bot_mode_dm, "_dm_dir", lambda: tmp_path)
    return home, authority, calls


def test_the_door_is_asked_for_a_new_session_and_the_ack_names_it(tmp_path, monkeypatch):
    home, authority, calls = _setup(tmp_path, monkeypatch)
    agent = _FakeAgent(home, title="Team Planning", platform="desktop")

    result = json.loads(message_agent_tool(target="researcher", message="please take the release review",
                                           new_session="  Release   review ", agent=agent, task_id="side-1"))

    assert result["status"] == "queued", result
    params = authority.calls[0][1]
    assert params["new_session"] == "Release review" and "session_id" not in params
    assert (result["session_id"], result["session_title"]) == ("local-new", "Release review")
    assert "Release review" in result["detail"]
    # The runner's replays carry the same destination: it is pinned in the intent.
    _, dm_file, _, _ = _runner_parts(calls[0]["command"])
    intent = json.loads(Path(bot_mode_dm._live_intent_file(dm_file)).read_text(encoding="utf-8"))
    assert intent["new_session"] == "Release review"


def test_an_untitled_new_session_is_still_reported_as_a_new_session(tmp_path, monkeypatch):
    """The owner lost every title race: no ``session_title`` comes back. The ack must not tell the
    sender the work went to the Bot Chat."""
    home, authority, _calls = _setup(tmp_path, monkeypatch)
    from bots import live_delivery as live
    monkeypatch.setattr(live, "authority_delivery", lambda h, p: {**authority(h, p), "session_id": "local-new"})
    result = json.loads(message_agent_tool(target="researcher", message="brief", new_session="Release review",
                                           agent=_FakeAgent(home, title="Team Planning", platform="desktop")))
    assert result["status"] == "queued" and result["session_id"] == "local-new", result
    assert "session_title" not in result
    assert "Bot Chat" not in result["detail"] and "new session" in result["detail"], result["detail"]


def test_without_new_session_the_dm_still_goes_to_the_pinned_bot_chat(tmp_path, monkeypatch):
    home, authority, _calls = _setup(tmp_path, monkeypatch)
    result = json.loads(message_agent_tool(target="researcher", message="quick question",
                                           agent=_FakeAgent(home, title="Bot Chat")))
    params = authority.calls[0][1]
    assert "new_session" not in params and params["session_id"] == "local-bot"
    assert "session_title" not in result


def test_a_replay_of_the_runner_asks_for_the_same_new_session(tmp_path, monkeypatch):
    home, authority, calls = _setup(tmp_path, monkeypatch)
    message_agent_tool(target="researcher", message="brief", new_session="Release review",
                       agent=_FakeAgent(home, title="Team Planning", platform="desktop"))
    _, dm_file, _, profile_home = _runner_parts(calls[0]["command"])
    # The runner re-admits from the pinned intent alone (no new_session argument of its own).
    bot_mode_dm._admit_live_dm(Path(profile_home), dm_file)
    assert [p.get("new_session") for _h, p in authority.calls] == ["Release review", "Release review"]
    assert len({p["id"] for _h, p in authority.calls}) == 1


def test_a_remote_or_peer_target_cannot_ask_for_a_new_session(tmp_path, monkeypatch):
    _capture_spawn(monkeypatch)
    home = _managed_home(tmp_path, teammates=("researcher",), peers=("spark",))
    agent = _FakeAgent(home, title="Bot Chat")
    for target in ("spark", "spark/analyst", "nobody@laptop", "nobody"):
        result = json.loads(message_agent_tool(target=target, message="hi", new_session="Review", agent=agent))
        assert "error" in result, (target, result)
        assert "status" not in result, (target, result)


def test_a_connection_qualified_target_never_reaches_a_local_look_alike(tmp_path, monkeypatch):
    """'bob@mini' names the remote bob. A local bot whose friendly name slugs to 'bob-mini' must not
    take a new-session hand-off meant for it: refused as local-only, nothing sent anywhere."""
    from bots import relay as bot_relay
    calls = _capture_spawn(monkeypatch)
    home = _managed_home(tmp_path, teammates=("researcher",))
    (home / "profiles" / "researcher" / "profile.yaml").write_text(
        "display_name: Bob Mini\nui_meta:\n  hermes-bots:\n    title: Bob Mini\n", encoding="utf-8")
    authority = _canonical_target(monkeypatch, home / "profiles" / "researcher")
    bot_relay.write_remote_roster(home, [
        {"profile": "bob", "handle": "bob", "connection_id": "mini", "connection_label": "mini"}])
    agent = _FakeAgent(home, title="Bot Chat")

    refused = json.loads(message_agent_tool(target="bob@mini", message="hi", new_session="Review", agent=agent))
    assert "error" in refused and "status" not in refused, refused
    assert authority.calls == [] and calls == [] and bot_relay.claim_pending_envelopes(home) == []
    # Without new_session the same target still relays to the remote bob.
    relayed = json.loads(message_agent_tool(target="bob@mini", message="hi", agent=agent))
    assert relayed["status"] == "queued", relayed
    assert authority.calls == [] and len(bot_relay.claim_pending_envelopes(home)) == 1


def test_the_senders_own_name_is_refused_not_relayed_without_new_session(tmp_path, monkeypatch):
    """'default' from the default bot can only mean a same-named bot on another machine: a
    new-session hand-off is refused there, never relayed with new_session silently dropped."""
    from bots import relay as bot_relay
    _capture_spawn(monkeypatch)
    home = _managed_home(tmp_path)
    bot_relay.write_remote_roster(home, [
        {"profile": "default", "handle": "hermes", "connection_id": "cloud-1", "connection_label": "Cloud"}])
    result = json.loads(message_agent_tool(target="default", message="hi", new_session="Review",
                                           agent=_FakeAgent(home)))
    assert "error" in result and "status" not in result, result
    assert bot_relay.claim_pending_envelopes(home) == []


def test_a_bad_title_is_refused_before_anything_is_sent(tmp_path, monkeypatch):
    home, authority, calls = _setup(tmp_path, monkeypatch)
    agent = _FakeAgent(home, title="Bot Chat")
    for title in ("x" * 101, "Bot Chat 2"):
        result = json.loads(message_agent_tool(target="researcher", message="hi", new_session=title, agent=agent))
        assert "error" in result, (title, result)
    assert authority.calls == [] and calls == []


def test_the_schema_offers_new_session_and_says_to_ask_the_user_first():
    function = message_agent_tool_schema()["function"]
    assert "new_session" in function["parameters"]["properties"]
    assert function["parameters"]["required"] == ["target"]
    assert "ASK them first" in function["description"] and "new session" in function["description"]
