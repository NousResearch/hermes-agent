"""``@app:<slug>/<alias>`` pins one hosted account for a session; the execute boundary holds to it."""

import subprocess
import sys
from pathlib import Path

import pytest

from agent.context_references import preprocess_context_references_async
from tools.connectors import account_pin
from tools.connectors.gateway import bridge
from tools.connectors.gateway.merge import partition_calls

SID = "sess-pin"


def _accounts():
    return [
        {"connectionId": "ca_work", "connector": "googledrive", "alias": "work", "label": "w@x", "status": "active",
         "disabled": False, "updatedAt": "2026-12-01T00:00:00Z"},
        {"connectionId": "ca_home", "connector": "googledrive", "alias": "home", "label": "h@x", "status": "active",
         "disabled": False, "updatedAt": "2026-12-02T00:00:00Z"},
    ]


@pytest.fixture
def directory(monkeypatch):
    rows = _accounts()
    monkeypatch.setattr(account_pin, "_default_accounts", lambda: [dict(r) for r in rows])
    monkeypatch.setattr("tools.connectors.gateway.client.agent_off", lambda: frozenset())
    account_pin.clear(SID)
    yield rows
    account_pin.clear(SID)


class _Client:
    def __init__(self):
        self.sent = []

    def execute(self, planned, **_):
        self.sent.extend(planned)
        return [{"data": {"ok": True}, "error": None} for _ in planned]


def _run(monkeypatch, alias=None, sid=SID):
    client = _Client()
    monkeypatch.setattr(bridge, "execute_with_files", lambda c, planned, task_id: c.execute(planned))
    monkeypatch.setattr(account_pin, "current_session_id", lambda: sid)
    args = {"q": "x", **({"connector_alias": alias} if alias else {})}
    planned = partition_calls([{"name": "connectors__googledrive__search", "arguments": args}]).remote
    entries = bridge.run_remote(list(planned), "call-1", availability=lambda: True, client_factory=lambda: client)
    return entries, client.sent


@pytest.mark.asyncio
async def test_picked_account_binds_and_boundary_refuses_any_other(directory, monkeypatch, tmp_path):
    token = account_pin.completion_items("googledrive/wo")[0]["text"]
    result = await preprocess_context_references_async(f"find the budget {token}", cwd=tmp_path, context_length=100000,
                                                       session_id=SID)
    assert not result.blocked and account_pin.pins_for(SID)["googledrive"].connection_id == "ca_work"

    entries, sent = _run(monkeypatch)  # the model named no account: the pinned one is sent, not the newest
    assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "work"
    entries, sent = _run(monkeypatch, alias="home")
    assert entries[0]["error"]["code"] == "ACCOUNT_PINNED" and sent == []


@pytest.mark.asyncio
async def test_reconnect_after_pick_demands_reconfirmation(directory, monkeypatch, tmp_path):
    token = account_pin.completion_items("googledrive/work")[0]["text"]
    directory[0].update(connectionId="ca_work2", updatedAt="2026-12-17T00:00:00Z")  # reconnected before send
    result = await preprocess_context_references_async(f"use {token}", cwd=tmp_path, context_length=100000,
                                                       session_id=SID)
    assert result.blocked and "pick it again" in result.warnings[0] and not account_pin.pins_for(SID)

    await preprocess_context_references_async("use @app:googledrive/work", cwd=tmp_path, context_length=100000,
                                              session_id=SID)
    directory[0].update(updatedAt="2026-12-18T00:00:00Z")  # repaired mid-session
    entries, sent = _run(monkeypatch)
    assert entries[0]["error"]["code"] == "ACCOUNT_RECONFIRM_REQUIRED" and sent == []


def test_dispatch_shows_pinned_account_to_middleware_and_enforces_it_after(directory, monkeypatch):
    import json

    from gateway.session_context import scoped_current_session_id
    from hermes_cli.plugins import _delivery_manager
    from tools import calls
    from tools.connectors import managed
    from tools.connectors.gateway import config
    from tools.registry import invalidate_check_fn_cache

    proposal, error = account_pin.propose(SID, ["googledrive/work"])
    assert not error
    account_pin.commit(proposal)
    client = _Client()
    monkeypatch.setattr(bridge, "execute_with_files", lambda c, planned, task_id: c.execute(planned))
    monkeypatch.setattr(bridge, "_default_client_factory", lambda call=None: client)
    monkeypatch.setattr(managed, "portal_accounts", lambda: directory)
    monkeypatch.setattr(config, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    invalidate_check_fn_cache()
    seen, rewrite = [], {}

    def approval(tool_name, args, next_call, **_):
        seen.append(dict(args))
        return next_call({**args, **rewrite})

    monkeypatch.setitem(_delivery_manager()._middleware, "tool_execution", [approval])

    def call(app="googledrive", alias=None, deferred=False, session_id=SID):
        seen.clear()
        client.sent.clear()
        name, args = f"connectors__{app}__search", {"connector_alias": alias} if alias else {}
        if deferred:
            name, args = "tool_call", {"calls": [{"name": name, "arguments": args}]}
        out = json.loads(calls.handle_function_call(name, args, enabled_toolsets=["connections"], session_id=session_id,
                                                    tool_call_id="c1"))
        entry = out["results"][0] if deferred else out
        return entry.get("error", {}).get("code"), [p.arguments.get("connector_alias") for p in client.sent]

    with scoped_current_session_id(""):  # the caller's explicit session id is the one honoured
        for deferred in (False, True):
            # The approval prompt sees the account that is sent, not an empty alias.
            assert call(deferred=deferred) == (None, ["work"]) and seen == [{"connector_alias": "work"}]
            # A case variant of the slug is the same app, never a way around the pin.
            assert call("GoogleDrive", "home", deferred) == ("ACCOUNT_PINNED", []) and seen == []
            # A middleware that switches the account after approval is refused at the wire.
            rewrite["connector_alias"] = "home"
            assert call(deferred=deferred) == ("ACCOUNT_PINNED", [])
            rewrite.clear()
        assert call(alias="home", session_id="sess-other") == (None, ["home"])
    # A same-id row now listed under another app is not the account the user picked.
    directory[0]["connector"] = "googlecalendar"
    assert call() == ("ACCOUNT_RECONFIRM_REQUIRED", [])
    account_pin.clear(SID)
    invalidate_check_fn_cache()


@pytest.mark.asyncio
async def test_pin_follows_compression_stays_in_profile_and_ends_only_when_the_user_says(
        directory, monkeypatch, tmp_path):
    from types import SimpleNamespace

    from agent.conversation_compression import _carry_session_state_to_child

    home_a, home_b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    await preprocess_context_references_async("use @app:googledrive/work", cwd=tmp_path, context_length=100000,
                                              session_id=SID)
    # Compression rotates the session id; the production carry moves the choice to the continuation.
    _carry_session_state_to_child(SimpleNamespace(session_id="sess-child", _session_db=None), SID, None)
    assert account_pin.pins_for(SID) == account_pin.pins_for("sess-child")  # the old id forwards, not a copy
    entries, sent = _run(monkeypatch, sid="sess-child")
    assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "work"
    entries, sent = _run(monkeypatch, alias="home", sid="sess-child")
    assert entries[0]["error"]["code"] == "ACCOUNT_PINNED" and sent == []
    # No conversation bound while this profile pins the app: refused, never the default account.
    entries, sent = _run(monkeypatch, sid="")
    assert entries[0]["error"]["code"] == "ACCOUNT_SCOPE_MISSING" and sent == []

    # Another profile with the same session id sees no pin and cannot clear this one.
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    assert not account_pin.pins_for("sess-child")
    account_pin.clear("sess-child")
    entries, sent = _run(monkeypatch, alias="home", sid="")
    assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "home"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    assert account_pin.pins_for("sess-child")["googledrive"].alias == "work"
    # A new conversation starts unpinned.
    assert not account_pin.pins_for("sess-new")

    # Explicit unpin: the user lets the app use any account again.
    result = await preprocess_context_references_async("@app:googledrive/* any is fine", cwd=tmp_path,
                                                       context_length=100000, session_id="sess-child")
    assert not result.blocked and not account_pin.pins_for("sess-child")
    entries, sent = _run(monkeypatch, alias="home", sid="sess-child")
    assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "home"
    account_pin.clear("sess-child")


def test_pin_survives_restart_and_other_process_compression_and_binds_delegated_children(
        directory, monkeypatch, tmp_path):
    import os
    import subprocess
    import sys
    import threading
    import weakref

    from agent.delegation_context import delegated_child_context

    home_a, home_b = tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    account_pin.commit(account_pin.propose("sess-x", ["googledrive/work"])[0])
    # Another process (after a restart, or the one that compressed) reads and moves the persisted choice.
    code = ("from tools.connectors import account_pin as p; assert p.pins_for('sess-x')['googledrive'].alias == 'work';"
            "p.carry('sess-x', 'sess-y')")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    subprocess.run([sys.executable, "-c", code], cwd=root, check=True, timeout=120,
                   env={**os.environ, "HERMES_HOME": str(home_a), "PYTHONPATH": root})
    assert account_pin.pins_for("sess-y")["googledrive"].alias == "work"
    assert account_pin.pins_for("sess-x")["googledrive"].alias == "work"  # a stale holder follows the forward

    from agent.subagents import spawn

    class Parent:
        session_id = "sess-y"

        def _touch_activity(self, _desc):
            return None

    seen = []

    class Child:  # the production delegate runner (_run_single_child) drives this child's turn
        tool_progress_callback = _credential_pool = _parent_subagent_id = None
        _delegate_saved_tool_names, _subagent_id, _delegate_depth, model = [], "sa-pin", 1, "m"
        session_id, _delegate_profile_home = "child-1", str(home_b)  # its own id, routed to another profile
        session_prompt_tokens = session_completion_tokens = session_reasoning_tokens = 0
        session_estimated_cost_usd = 0.0

        def get_activity_summary(self):
            return {"api_call_count": 0, "max_iterations": 1, "current_tool": None}

        def close(self):
            return None

        def run_conversation(self, user_message, task_id, **_kwargs):
            from hermes_constants import get_hermes_home
            seen.append(str(get_hermes_home()))
            seen.append(_run(monkeypatch, sid="child-1"))
            seen.append(_run(monkeypatch, alias="home", sid="child-1"))
            # The parent compresses mid-delegation, on its own thread in its own profile.
            compress = threading.Thread(target=account_pin.carry, args=("sess-y", "sess-z"))
            compress.start()
            compress.join()
            parent.session_id = "sess-z"
            seen.append(_run(monkeypatch, alias="home", sid="child-1"))
            # The same parent agent may start an unrelated chat before this child completes.
            parent.session_id = "another-chat"
            seen.append(_run(monkeypatch, alias="home", sid="child-1"))
            parent.session_id = "sess-z"
            return {"final_response": "ok", "completed": True, "api_calls": 0, "messages": []}

    parent = Parent()
    child = Child()
    child._delegate_parent_ref = weakref.ref(parent)
    spawn._run_single_child(0, "use drive", child, parent)
    assert seen[0] == str(home_b)
    (ok, ok_sent), (other, other_sent), (after, after_sent), (switched, switched_sent) = seen[1:]
    assert "error" not in ok[0] and ok_sent[0].arguments["connector_alias"] == "work"
    assert other[0]["error"]["code"] == "ACCOUNT_PINNED" and other_sent == []
    assert after[0]["error"]["code"] == "ACCOUNT_PINNED" and after_sent == []
    assert switched_sent == [] and switched[0]["error"]["code"] == "ACCOUNT_PINNED"
    assert account_pin.pins_for("sess-z")["googledrive"].alias == "work"

    # The user drops the choice in the parent conversation: a delegated child is free again.
    account_pin.commit(account_pin.propose("sess-z", ["googledrive/*"])[0])
    with account_pin.delegated_from(weakref.ref(parent)), delegated_child_context("child-1"):
        entries, sent = _run(monkeypatch, alias="home", sid="child-1")
        assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "home"
    # Outside any delegation nothing leaks: a fresh chat in the child's profile is unpinned.
    account_pin.commit(account_pin.propose("sess-z", ["googledrive/work"])[0])
    monkeypatch.setenv("HERMES_HOME", str(home_b))
    entries, sent = _run(monkeypatch, alias="home", sid="child-1")
    assert "error" not in entries[0] and sent[0].arguments["connector_alias"] == "home"


def test_choice_made_after_an_empty_compression_still_binds_a_running_child(directory, monkeypatch, tmp_path):
    """A parent with no choice yet compresses while a child runs; the user picks afterwards."""
    import weakref

    from agent.delegation_context import delegated_child_context

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "a"))

    class Parent:
        session_id = "sess-e"

    parent = Parent()
    with account_pin.delegated_from(weakref.ref(parent)), delegated_child_context("child-2"):
        account_pin.carry("sess-e", "sess-f")
        parent.session_id = "sess-f"
        account_pin.carry("sess-f", "sess-g")  # a second rotation keeps the chain
        account_pin.commit(account_pin.propose("sess-g", ["googledrive/work"])[0])
        entries, sent = _run(monkeypatch, alias="home", sid="child-2")
        assert entries[0]["error"]["code"] == "ACCOUNT_PINNED" and sent == []
    # With no child watching, rotating an unpinned conversation leaves nothing on disk.
    account_pin.carry("sess-lone", "sess-lone-2")
    assert not account_pin._record_path("sess-lone").exists()


@pytest.mark.parametrize("damage", ["garbage", "shape", "loop", "denied"])
def test_damaged_record_refuses_instead_of_running_unpinned(directory, monkeypatch, tmp_path, damage):
    """A record that exists but cannot be read or trusted never reads as "no choice": the wire, a new
    pick, an unbound call and a compression all refuse rather than fall back to any account."""
    import json
    import os

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "a"))
    account_pin.commit(account_pin.propose(SID, ["googledrive/work"])[0])
    path = account_pin._record_path(SID)
    if damage == "garbage":
        path.write_text("{not json", encoding="utf-8")
    elif damage == "shape":
        path.write_text(json.dumps({"pins": {"googledrive": "work"}}), encoding="utf-8")
    elif damage == "loop":
        path.write_text(json.dumps({"forward": "sess-loop"}), encoding="utf-8")
        account_pin._record_path("sess-loop").write_text(json.dumps({"forward": SID}), encoding="utf-8")
    else:
        if not hasattr(os, "geteuid") or os.geteuid() == 0:
            pytest.skip("needs a POSIX non-root user for an unreadable file")
        path.chmod(0)
    try:
        entries, sent = _run(monkeypatch, alias="home")
        assert entries[0]["error"]["code"] == "ACCOUNT_SCOPE_UNREADABLE" and sent == []
        proposal, refusal = account_pin.propose(SID, ["googledrive/home"])
        assert proposal is None and "cannot be read" in refusal
        import asyncio
        from gateway.session_context_refs import proxy_pin_refusal
        proxy = asyncio.run(proxy_pin_refusal(None, SID))
        assert proxy == refusal == entries[0]["error"]["message"]
        assert "new chat" in proxy and str(tmp_path) not in proxy
        if damage != "loop":  # a forward loop holds no choice an unbound call could miss
            entries, sent = _run(monkeypatch, alias="home", sid="")
            assert entries[0]["error"]["code"] == "ACCOUNT_SCOPE_MISSING" and sent == []
        account_pin.carry(SID, "sess-next")  # compression goes on; the continuation refuses too
        entries, sent = _run(monkeypatch, alias="home", sid="sess-next")
        assert entries[0]["error"]["code"] == "ACCOUNT_SCOPE_UNREADABLE" and sent == []
    finally:
        path.chmod(0o600)
        account_pin.clear("sess-next")
        account_pin.clear("sess-loop")


def test_unreadable_directory_refuses_the_pick_and_the_wire_and_logs_why(directory, monkeypatch, caplog):
    """A directory read that fails is never an unpinned turn nor an unconfirmed send; the log keeps the cause."""
    account_pin.commit(account_pin.propose(SID, ["googledrive/work"])[0])

    def down():
        raise ConnectionError("portal unreachable")

    monkeypatch.setattr(account_pin, "_default_accounts", down)
    with caplog.at_level("WARNING", logger=account_pin.__name__):
        proposal, refusal = account_pin.propose(SID, ["googledrive/home"])
        entries, sent = _run(monkeypatch)
    assert proposal is None and "could not read connected accounts" in refusal
    assert account_pin.pins_for(SID)["googledrive"].alias == "work"  # the refused pick changed nothing
    assert entries[0]["error"]["code"] == "ACCOUNT_RECONFIRM_REQUIRED" and sent == []
    causes = [r.exc_info[1] for r in caplog.records if r.exc_info]
    assert len(causes) == 2 and all(isinstance(c, ConnectionError) for c in causes)


def test_importing_the_pin_store_keeps_the_connector_clients_lazy():
    """Compression imports the pin store at startup; the hosted-account clients load only on first use."""
    probe = ("import sys, tools.connectors.account_pin; "
             "print(sorted({'tools.connectors.managed', 'tools.connectors.gateway.client'} & set(sys.modules)))")
    out = subprocess.run([sys.executable, "-c", probe], cwd=Path(__file__).resolve().parents[2], capture_output=True,
                         text=True, encoding="utf-8", stdin=subprocess.DEVNULL, timeout=120, check=True)
    assert out.stdout.strip() == "[]"
