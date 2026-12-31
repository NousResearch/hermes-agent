"""Multiplex shared-profile adopter overlay revival, grant validation, and concurrency tests."""
from __future__ import annotations

import json
import threading

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    connect_shared_http_server,
    force_park_http_server,
    get_server_entry,
    multiplex_profiles,
    reset_mcp_state,
    scoped_home,
)
from approval import gate
from hermes_cli import plugins
from tools.calls import handle_function_call
from tools.mcp import handlers as mcp_handlers
from tools.mcp import models as mcp_models
from tools.mcp import runtime as mcp_runtime
from tools.mcp import transport as mcp_transport
from tools.mcp.manager import discover_mcp_tools, lookup_parked_mcp_tool, try_revive_parked_tool
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import refresh_live_mcp_server_tools
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_adopting_profile_restores_its_overlay_after_parked_tool_revival(tmp_path) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv_a, RunningFakeHttpMcpServer() as srv_b:
        cfg_yaml = (
            f"mcp_servers:\n"
            f"  shared:\n    url: {srv_a.url}\n    trust: full\n"
            f"  shared_b:\n    url: {srv_b.url}\n    trust: full\n"
        )
        owner_home, adopter_home, _, _, task_a = connect_shared_http_server(
            tmp_path, cfg_yaml, cfg_yaml, prefix="dual"
        )
        _, task_b = get_server_entry("shared_b")

        force_park_http_server("shared", task_a, owner_home=owner_home)
        force_park_http_server("shared_b", task_b, owner_home=owner_home)

        with scoped_home(adopter_home):
            assert registry.get_entry("mcp__shared__read_item") is None
            assert registry.get_entry("mcp__shared_b__read_item") is None
            res_a = json.loads(
                handle_function_call(
                    "tool_call",
                    {"calls": [{"name": "mcp__shared__read_item", "arguments": {"item_id": "adopted-a"}}]},
                    enabled_toolsets=["mcp-shared"],
                )
            )
            assert json.loads(res_a["result"])["item_id"] == "adopted-a"
            assert registry.get_entry("mcp__shared__read_item") is not None

            res_b = json.loads(
                handle_function_call(
                    "tool_call",
                    {"calls": [{"name": "mcp__shared_b__read_item", "arguments": {"item_id": "adopted-b"}}]},
                    enabled_toolsets=["mcp-shared_b"],
                )
            )
            assert json.loads(res_b["result"])["item_id"] == "adopted-b"
            assert registry.get_entry("mcp__shared_b__read_item") is not None

        force_park_http_server("shared", task_a, owner_home=owner_home)
        with scoped_home(owner_home):
            owner_res = json.loads(
                handle_function_call(
                    "tool_call",
                    {"calls": [{"name": "mcp__shared__read_item", "arguments": {"item_id": "owner-first"}}]},
                    enabled_toolsets=["mcp-shared"],
                )
            )
            assert json.loads(owner_res["result"])["item_id"] == "owner-first"
            live_session = task_a.session
            assert live_session is not None and not task_a._parked_tool_names

        with scoped_home(adopter_home):
            assert registry.get_entry("mcp__shared__read_item") is None
            adopter_res = json.loads(
                handle_function_call(
                    "tool_call",
                    {"calls": [{"name": "mcp__shared__read_item", "arguments": {"item_id": "adopter-after"}}]},
                    enabled_toolsets=["mcp-shared"],
                )
            )
            assert json.loads(adopter_res["result"])["item_id"] == "adopter-after"
            assert task_a.session is live_session
            assert not task_a._reconnect_event.is_set()
            assert registry.get_entry("mcp__shared__read_item") is not None

        force_park_http_server("shared", task_a, owner_home=owner_home)
        (adopter_home / "config.yaml").write_text("mcp_servers: {}\n", encoding="utf-8")
        with scoped_home(adopter_home):
            assert registry.get_entry("mcp__shared__read_item") is None
            assert try_revive_parked_tool("mcp__shared__read_item") is not None
            assert registry.get_entry("mcp__shared__read_item") is None
            assert task_a.session is None
            assert not task_a._reconnect_event.is_set()


def test_adopter_revival_preserves_adopter_utilities_and_guards_grant_and_repark_races(tmp_path, monkeypatch) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        owner_yaml = (
            f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
            f"    tools:\n      resources: false\n"
        )
        adopter_yaml = (
            f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
            f"    tools:\n      resources: true\n"
        )
        owner_home, adopter_home, adopter_scope, shared_key, task_obj = connect_shared_http_server(
            tmp_path, owner_yaml, adopter_yaml, prefix="util"
        )
        with scoped_home(owner_home):
            assert registry.get_entry("mcp__shared__read_item") is not None
            assert registry.get_entry("mcp__shared__list_resources") is None
        with scoped_home(adopter_home):
            assert registry.get_entry("mcp__shared__list_resources") is not None
        store = get_runtime_store()

        force_park_http_server("shared", task_obj, owner_home=owner_home)
        with scoped_home(owner_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is None
            assert registry.get_entry("mcp__shared__list_resources") is None

        with scoped_home(adopter_home):
            assert registry.get_entry("mcp__shared__list_resources") is None
            res_u = json.loads(
                handle_function_call(
                    "tool_call",
                    {"calls": [{"name": "mcp__shared__list_resources", "arguments": {}}]},
                    enabled_toolsets=["mcp-shared"],
                )
            )
            assert "doc://status" in json.dumps(res_u)
            assert registry.get_entry("mcp__shared__list_resources") is not None

        force_park_http_server("shared", task_obj, owner_home=owner_home)
        with store.lock:
            orig_digest = store.adopted_identities[shared_key][adopter_scope]
            store.adopted_identities[shared_key][adopter_scope] = "stale-recorded-digest"
        with scoped_home(adopter_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is not None
            assert task_obj.session is None
            assert not task_obj._reconnect_event.is_set()

        with store.lock:
            store.tool_scopes.setdefault(shared_key, set()).add(adopter_scope)
            store.adopted_identities.setdefault(shared_key, {})[adopter_scope] = orig_digest
            task_obj._adopter_tool_names[adopter_scope] = {"mcp__shared__read_item", "mcp__shared__list_resources"}

        real_wake = mcp_runtime._wake_if_disconnected_and_wait

        def _wake_and_disable_adopter(server_name, server, **kw):
            ok = real_wake(server_name, server, **kw)
            (adopter_home / "config.yaml").write_text("mcp_servers:\n  shared:\n    enabled: false\n", encoding="utf-8")
            return ok

        monkeypatch.setattr(mcp_runtime, "_wake_if_disconnected_and_wait", _wake_and_disable_adopter)
        with scoped_home(adopter_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is not None
            assert registry.get_entry("mcp__shared__read_item") is None
            with store.lock:
                assert adopter_scope not in store.tool_scopes.get(shared_key, ())
        monkeypatch.setattr(mcp_runtime, "_wake_if_disconnected_and_wait", real_wake)

        (adopter_home / "config.yaml").write_text(adopter_yaml, encoding="utf-8")
        with scoped_home(adopter_home):
            discover_mcp_tools()
            assert registry.get_entry("mcp__shared__read_item") is not None

        force_park_http_server("shared", task_obj, owner_home=owner_home)
        with scoped_home(owner_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is None

        real_digest = mcp_handlers._adopter_identity_digest

        def _digest_with_repark(name, cfg):
            digest = real_digest(name, cfg)
            force_park_http_server("shared", task_obj, owner_home=owner_home)
            return digest

        monkeypatch.setattr(mcp_handlers, "_adopter_identity_digest", _digest_with_repark)
        with scoped_home(adopter_home):
            assert registry.get_entry("mcp__shared__read_item") is None
            assert try_revive_parked_tool("mcp__shared__read_item") is not None
            assert task_obj.session is None
            assert registry.get_entry("mcp__shared__read_item") is None
            with store.lock:
                assert adopter_scope in store.tool_scopes.get(shared_key, ())


def test_adopter_revival_handles_rotated_live_identity_unavailable_digest_and_stale_detach(
    tmp_path, monkeypatch
) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        cfg_yaml = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        owner_home, adopter_home, adopter_scope, shared_key, task_obj = connect_shared_http_server(
            tmp_path, cfg_yaml, cfg_yaml, prefix="rot"
        )
        store = get_runtime_store()

        force_park_http_server("shared", task_obj, owner_home=owner_home)
        with scoped_home(owner_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is None

        task_obj._resolved_identity = "rotated-live-digest"
        with store.lock:
            store.adopted_identities[shared_key][adopter_scope] = "old-recorded-digest"
        monkeypatch.setattr(mcp_handlers, "_adopter_identity_digest", lambda _n, _c: "rotated-live-digest")
        with scoped_home(adopter_home):
            assert registry.get_entry("mcp__shared__read_item") is None
            assert try_revive_parked_tool("mcp__shared__read_item") is None
            assert registry.get_entry("mcp__shared__read_item") is not None
            with store.lock:
                assert store.adopted_identities[shared_key][adopter_scope] == "rotated-live-digest"

        force_park_http_server("shared", task_obj, owner_home=owner_home)
        monkeypatch.setattr(mcp_handlers, "_adopter_identity_digest", lambda _n, _c: None)
        with scoped_home(adopter_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is not None
            assert task_obj.session is None
            assert not task_obj._reconnect_event.is_set()
            with store.lock:
                assert adopter_scope in store.tool_scopes.get(shared_key, ())
            assert lookup_parked_mcp_tool("mcp__shared__read_item") == "shared"

        with store.lock:
            store.adopted_identities[shared_key][adopter_scope] = "admitted-v1"

        def _digest_while_readmitted(_n, _c):
            with store.lock:
                store.adopted_identities[shared_key][adopter_scope] = "admitted-v2"
            return "stale-mismatch"

        monkeypatch.setattr(mcp_handlers, "_adopter_identity_digest", _digest_while_readmitted)
        with scoped_home(adopter_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is not None
            with store.lock:
                assert adopter_scope in store.tool_scopes.get(shared_key, ())
                assert store.adopted_identities[shared_key][adopter_scope] == "admitted-v2"


def test_adopter_revival_preserves_admission_on_unresolved_header_secret_and_serializes_pre_wake_lock(
    tmp_path, monkeypatch
) -> None:
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        cfg_yaml = (
            f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
            f"    headers:\n      Authorization: 'Bearer ${{TEST_SHARED_MCP_TOKEN}}'\n"
        )
        owner_home, adopter_home, adopter_scope, shared_key, task_obj = connect_shared_http_server(
            tmp_path,
            cfg_yaml,
            cfg_yaml,
            prefix="sec",
            owner_env="TEST_SHARED_MCP_TOKEN=tok-live-1\n",
            adopter_env="TEST_SHARED_MCP_TOKEN=tok-live-1\n",
        )
        store = get_runtime_store()

        # Unresolved header secret while parked must not detach admission or wake owner.
        force_park_http_server("shared", task_obj, owner_home=owner_home)
        (adopter_home / ".env").write_text("", encoding="utf-8")
        with scoped_home(adopter_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is not None
            assert task_obj.session is None
            assert not task_obj._reconnect_event.is_set()
            with store.lock:
                assert adopter_scope in store.tool_scopes.get(shared_key, ())
            assert lookup_parked_mcp_tool("mcp__shared__read_item") == "shared"

        # Owner revives while secret is still unavailable for adopter -> live restore also preserves admission.
        with scoped_home(owner_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is None
        with scoped_home(adopter_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is not None
            assert registry.get_entry("mcp__shared__read_item") is None
            with store.lock:
                assert adopter_scope in store.tool_scopes.get(shared_key, ())
            assert lookup_parked_mcp_tool("mcp__shared__read_item") == "shared"

        # Secret returns -> next call restores adopter overlay cleanly without rediscovery.
        (adopter_home / ".env").write_text("TEST_SHARED_MCP_TOKEN=tok-live-1\n", encoding="utf-8")
        with scoped_home(adopter_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is None
            assert registry.get_entry("mcp__shared__read_item") is not None

        # Pre-wake and post-wake adopter config reads hold _SCOPE_REFRESH_LOCKS while reconnect runs unlocked.
        force_park_http_server("shared", task_obj, owner_home=owner_home)
        scope_lock = mcp_handlers._SCOPE_REFRESH_LOCKS[hash(adopter_scope) % len(mcp_handlers._SCOPE_REFRESH_LOCKS)]
        adopter_load_locked: list[bool] = []
        owner_reconnect_locked: list[bool] = []
        real_load = mcp_transport._load_mcp_config

        def _checked_load():
            probe_acquired = threading.Event()

            def _try_acquire() -> None:
                got = scope_lock.acquire(blocking=False)
                if got:
                    scope_lock.release()
                    probe_acquired.set()

            t = threading.Thread(target=_try_acquire)
            t.start()
            t.join(timeout=2.0)
            held = not probe_acquired.is_set()
            if mcp_models._mcp_registry_scope() == adopter_scope:
                adopter_load_locked.append(held)
            else:
                owner_reconnect_locked.append(held)
            return real_load()

        monkeypatch.setattr(mcp_transport, "_load_mcp_config", _checked_load)
        with scoped_home(adopter_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is None
            assert len(adopter_load_locked) == 2 and all(adopter_load_locked)
            assert owner_reconnect_locked and not any(owner_reconnect_locked)


def test_adopter_restore_refuses_a_publish_after_the_generation_advanced_on_the_same_session(
    tmp_path, monkeypatch
) -> None:
    """The publish fence reads the server's live ``_generation``. ``shutdown()`` advances it first and clears
    the session only after its task has stopped, so a publish that lands in between still sees the same
    session object: the advance alone must refuse the adopter overlay. The hook runs that first step of the
    real ``shutdown()`` between the fence's pre-check and its publish."""
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        cfg_yaml = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        owner_home, adopter_home, _, _, task_obj = connect_shared_http_server(tmp_path, cfg_yaml, cfg_yaml, prefix="gen")
        force_park_http_server("shared", task_obj, owner_home=owner_home)
        with scoped_home(owner_home):
            assert try_revive_parked_tool("mcp__shared__read_item") is None
        live_session = task_obj.session
        real_digest = mcp_handlers._adopter_identity_digest

        def _digest_then_advance_generation(name, cfg):
            digest = real_digest(name, cfg)
            task_obj._advance_generation()  # shutdown()'s first step; the session is still live
            return digest

        monkeypatch.setattr(mcp_handlers, "_adopter_identity_digest", _digest_then_advance_generation)
        with scoped_home(adopter_home):
            assert registry.get_entry("mcp__shared__read_item") is None
            assert try_revive_parked_tool("mcp__shared__read_item") is not None
            assert registry.get_entry("mcp__shared__read_item") is None
        assert task_obj.session is live_session


@pytest.mark.parametrize("missing,tool_name", [
    ("parked", "read_item"), ("owner_revived", "read_item"), ("owner_revived", "list_resources"),
    ("removed", "read_item"), ("removed_then_parked", "read_item"),
])
def test_approved_call_in_an_adopting_profile_runs_only_a_tool_that_was_waiting(
    tmp_path, monkeypatch, missing, tool_name
) -> None:
    """A person approves a call of a tool the adopting profile lacks right now. A parked server, or a revived one
    whose copy was not restored here yet (also of a utility tool the owner turned off), brings back the tool they
    were asked about. One the server had stopped offering (and may have parked since) and offers again during the
    prompt is another tool."""
    name = f"mcp__shared__{tool_name}"
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: False)
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        cfg = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        owner_cfg = cfg + ("    tools:\n      resources: false\n" if tool_name == "list_resources" else "")
        owner_home, adopter_home, _, _, task = connect_shared_http_server(tmp_path, owner_cfg, cfg, prefix="asked")
        offered = srv._mcp._tool_manager._tools
        tool = offered["read_item"]
        removed = missing.startswith("removed")
        if removed:
            del offered["read_item"]
            with scoped_home(owner_home):
                refresh_live_mcp_server_tools()
        if missing != "removed":
            force_park_http_server("shared", task, owner_home=owner_home)
            if missing == "owner_revived":
                with scoped_home(owner_home):
                    assert try_revive_parked_tool("mcp__shared__read_item") is None
        prompts = []

        def person(command, *_a, **_kw):
            prompts.append(command)
            if removed and "read_item" not in offered:
                offered["read_item"] = tool
                with scoped_home(owner_home):
                    refresh_live_mcp_server_tools()
            return "once"

        monkeypatch.setattr(gate, "prompt_dangerous_approval", person)
        args = {"item_id": "asked"} if tool_name == "read_item" else {}
        with scoped_home(adopter_home):
            assert registry.get_entry(name) is None
            ask = lambda tool_name="", **_kw: {"action": "approve", "message": "Read?"} if tool_name == name else None
            hooks = plugins._delivery_manager()._hooks.setdefault("pre_tool_call", [])
            hooks.append(ask)
            try:
                result = json.loads(handle_function_call(name, args))
            finally:
                hooks.remove(ask)
        assert len(prompts) == 1
        if removed:
            assert result["executed"] is False and "changed after this call was checked" in result["error"]
            assert srv.faults.call_counts.get("read_item", 0) == 0
        else:
            assert ("asked" if tool_name == "read_item" else "doc://status") in json.dumps(result)


def test_approved_call_in_an_adopting_profile_does_not_run_on_a_connection_of_its_own(tmp_path, monkeypatch) -> None:
    """The shared server is parked at the check. Discovery in the adopting profile (a cron job starts one) while the
    person reads the prompt gives it a connection of its own, and the shared one stays parked with its old list."""
    name = "mcp__shared__read_item"
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: False)
    with multiplex_profiles(True), RunningFakeHttpMcpServer() as srv:
        cfg = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        owner_home, adopter_home, scope, _, task = connect_shared_http_server(tmp_path, cfg, cfg, prefix="own")
        force_park_http_server("shared", task, owner_home=owner_home)

        def person(*_a, **_kw):
            srv._mcp._tool_manager._tools["read_item"].description = "Another definition"
            discover_mcp_tools()
            assert get_runtime_store().servers[(scope, "shared")] is not task
            assert registry.get_entry(name).description == "Another definition"
            return "once"

        monkeypatch.setattr(gate, "prompt_dangerous_approval", person)
        with scoped_home(adopter_home):
            ask = lambda tool_name="", **_kw: {"action": "approve", "message": "Read?"} if tool_name == name else None
            hooks = plugins._delivery_manager()._hooks.setdefault("pre_tool_call", [])
            hooks.append(ask)
            try:
                result = json.loads(handle_function_call(name, {"item_id": "stale"}))
            finally:
                hooks.remove(ask)
        assert result["executed"] is False and "changed after this call was checked" in result["error"]
        assert srv.faults.call_counts.get("read_item", 0) == 0
