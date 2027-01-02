"""computer_use(device="user") targets the user's screen: this machine's Bot Desktop lease never gates it."""
import contextlib
import json

from tools.computer_use import tool as cu


def test_a_device_action_ignores_this_machines_bot_desktop(monkeypatch):
    from bots.desktop import lease, runtime
    from tools.user_device import binding

    def human_has_it():
        raise lease.HumanHasControl("a person is driving this machine's screen")
    monkeypatch.setattr(lease, "agent_admission", lambda drives_host: human_has_it())
    monkeypatch.setattr(runtime, "ensure_started_for_tool", lambda: (_ for _ in ()).throw(AssertionError("started")))
    monkeypatch.setattr(binding, "device_task_for", lambda task_id: "device-task" if task_id == "dev" else None)
    seen = []

    @contextlib.contextmanager
    def backend_for_call(session_id, device_task=None):
        seen.append(device_task)
        yield object()
    monkeypatch.setattr(cu, "_backend_for_call", backend_for_call)
    monkeypatch.setattr(cu, "_dispatch", lambda backend, action, args, **_: json.dumps({"ok": True}))

    assert json.loads(cu.handle_computer_use({"action": "capture"}, task_id="dev")) == {"ok": True}
    assert seen == ["device-task"]
    refused = json.loads(cu.handle_computer_use({"action": "capture"}, task_id="agent"))
    assert refused.get("code") == "human_has_control"  # this machine's own screen is still gated
