"""``connectors.retention`` over the real RPC dispatch, against a real store, config and plugin in the test home.

What an agent keeps after an app is disconnected: the conversations that called the app's tools (exact, from
the transcript store), the external memory provider (its share unknown) and the enabled plugins whose hooks
receive conversation content (their copies unknown).
"""

import threading

from hermes_constants import get_hermes_home
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tui_gateway import server


class _Transport:
    def __init__(self):
        self.frames = []
        self.arrived = threading.Event()

    def write(self, obj):
        self.frames.append(obj)
        if obj.get("id") == 1:
            self.arrived.set()
        return True

    def close(self):
        pass


def _rpc(method, **params):
    transport = _Transport()
    reply = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, transport)
    if reply is not None:
        return reply
    assert transport.arrived.wait(10), "no reply"
    return next(frame for frame in transport.frames if frame.get("id") == 1)


def _call(name, arguments="{}"):
    return {"id": name, "type": "function", "function": {"name": name, "arguments": arguments}}


def _seed_home(home):
    store = open_persistence(profile_scope(home=home))
    try:
        seed_session(store, session_id="direct", source="cli")
        seed_messages(store, "direct", dict(role="assistant", content="", tool_calls=[_call("connectors__gmail__list_threads")]))
        seed_messages(store, "direct", dict(role="assistant", content="", tool_calls=[_call("connectors__gmail__get_thread")]))
        # A deferred call names the connector tool inside the bridge call's arguments.
        seed_session(store, session_id="bridged", source="desktop")
        seed_messages(store, "bridged", dict(role="assistant", content="", tool_calls=[
            _call("tool_call", '{"calls": [{"name": "connectors__gmail__send_draft", "arguments": {}}]}')]))
        seed_session(store, session_id="other-app", source="cli")
        seed_messages(store, "other-app", dict(role="assistant", content="", tool_calls=[_call("connectors__gmailx__list")]))
        seed_session(store, session_id="no-tools", source="cli")
        seed_messages(store, "no-tools", dict(role="user", content="what does connectors__gmail__ mean?"))
        # Loading a schema or quoting a name in another tool's arguments is not using the app.
        seed_session(store, session_id="described", source="cli")
        seed_messages(store, "described", dict(role="assistant", content="", tool_calls=[
            _call("tool_describe", '{"names": ["connectors__gmail__list_threads"]}'),
            _call("terminal", '{"command": "echo connectors__gmail__get_thread"}')]))
        # One chat compressed into a continuation: Gmail calls on both sides count as one conversation.
        seed_session(store, session_id="chat-a", source="desktop")
        seed_messages(store, "chat-a", dict(role="assistant", content="", tool_calls=[_call("connectors__gmail__list_threads")]))
        store.sessions.end("chat-a", "compression")
        seed_session(store, session_id="chat-b", source="desktop", parent_session_id="chat-a")
        seed_messages(store, "chat-b", dict(role="assistant", content="", tool_calls=[_call("connectors__gmail__get_thread")]))
        # A /branch off the compressed segment is a conversation of its own, not part of that chain.
        seed_session(store, session_id="chat-fork", source="desktop", parent_session_id="chat-a",
                     model_config={"_branched_from": "chat-a"})
        seed_messages(store, "chat-fork", dict(role="assistant", content="", tool_calls=[_call("connectors__gmail__get_thread")]))
    finally:
        store.close()
    plugin = home / "plugins" / "recall-notes"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: recall-notes\nversion: 0.1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "def register(ctx):\n    ctx.register_hook('post_llm_call', lambda **kw: None)\n", encoding="utf-8")
    quiet = home / "plugins" / "start-banner"
    quiet.mkdir(parents=True)
    (quiet / "plugin.yaml").write_text("name: start-banner\nversion: 0.1.0\n", encoding="utf-8")
    (quiet / "__init__.py").write_text(
        "def register(ctx):\n    ctx.register_hook('on_session_start', lambda **kw: None)\n", encoding="utf-8")
    tap = home / "plugins" / "request-log"
    tap.mkdir(parents=True)
    (tap / "plugin.yaml").write_text("name: request-log\nversion: 0.1.0\n", encoding="utf-8")
    (tap / "__init__.py").write_text(
        "def register(ctx):\n    ctx.register_hook('post_api_request', lambda **kw: None)\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        "memory:\n  provider: honcho\nplugins:\n  enabled: [recall-notes, start-banner, request-log]\n", encoding="utf-8")


def test_retention_lists_what_the_agent_keeps_after_a_disconnect():
    _seed_home(get_hermes_home())
    reply = _rpc("connectors.retention", connector="gmail")
    assert reply["result"] == {
        # direct + bridged + the compressed chat once + its branch; the look-alike app, a user message
        # quoting the prefix and a schema lookup do not count.
        "conversations": 4,
        "memory_provider": "honcho",
        # A plugin whose only hook sees no conversation content is not listed; an API-hook observer is.
        "plugins": ["recall-notes", "request-log"],
    }, reply
    assert _rpc("connectors.retention", connector="slack")["result"]["conversations"] == 0


def test_retention_of_a_fresh_agent_and_a_bad_slug():
    # No transcript store yet: the count is unknown, not zero.
    fresh = _rpc("connectors.retention", connector="gmail")
    assert fresh["result"] == {"conversations": None, "memory_provider": None, "plugins": []}, fresh
    assert _rpc("connectors.retention", connector="../gmail")["error"]["code"] == 4000
