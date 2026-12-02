"""Per-peer ownership of A2A tasks and contexts (spec 3.3.2 / 13.1): with named peer tokens, a
peer never reads, lists, cancels or continues another peer's work."""

from __future__ import annotations

import asyncio

from plugins.platforms.a2a import protocol
from tests.plugins.test_a2a_plugin import _make_live_adapter, _post_json, _send_body


def test_named_peers_cannot_reach_each_others_tasks_or_contexts(monkeypatch):
    """With per-peer tokens, a task and its context belong to the peer that created them: another
    peer gets TaskNotFound on every task method, an empty ListTasks, and a rejected send into the
    context (never a dispatch into the owner's session). The owner keeps full access."""
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("A2A_PEER_TOKENS", "alice:tok-alice,bob:tok-bob")
    dispatched: list = []
    adapter, base = _make_live_adapter(monkeypatch, reply_fn=lambda event: dispatched.append(event.source.user_id) or "ok")
    alice, bob = ({"Authorization": f"Bearer {t}"} for t in ("tok-alice", "tok-bob"))

    def rpc(headers, method, params):
        return _post_json(base + "/", {"jsonrpc": "2.0", "id": "1", "method": method, "params": params}, headers)

    def scenario():
        task = rpc(alice, "SendMessage", _send_body("remember teal-42")["params"])["result"]["task"]
        tid, ctx = task["id"], task["contextId"]
        refused = {m: rpc(bob, m, {"id": tid}).get("error", {}).get("code") for m in ("GetTask", "CancelTask")}
        bob_list = rpc(bob, "ListTasks", {})["result"]
        bob_send = rpc(bob, "SendMessage", _send_body("what did alice say?", ctx=ctx)["params"])["result"]["task"]
        alice_list = rpc(alice, "ListTasks", {})["result"]
        alice_again = rpc(alice, "SendMessage", _send_body("and again", ctx=ctx)["params"])["result"]["task"]
        return tid, refused, bob_list, bob_send, alice_list, alice_again, rpc(alice, "GetTask", {"id": tid})

    async def run():
        assert await adapter.connect() is True
        try:
            return await asyncio.to_thread(scenario)
        finally:
            await adapter.disconnect()

    tid, refused, bob_list, bob_send, alice_list, alice_again, alice_get = asyncio.run(run())
    assert refused == {"GetTask": protocol.ERR_TASK_NOT_FOUND, "CancelTask": protocol.ERR_TASK_NOT_FOUND}
    assert bob_list["tasks"] == [] and bob_list["totalSize"] == 0
    assert bob_send["status"]["state"] == protocol.STATE_REJECTED
    assert dispatched == ["alice", "alice"]  # bob's send never reached the agent
    assert tid in {t["id"] for t in alice_list["tasks"]} and bob_send["id"] not in {t["id"] for t in alice_list["tasks"]}
    assert alice_again["status"]["state"] == protocol.STATE_COMPLETED
    assert alice_get["result"]["status"]["state"] == protocol.STATE_COMPLETED
