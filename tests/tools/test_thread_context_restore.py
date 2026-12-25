"""A call dispatched to another thread runs under the dispatching thread's state, and leaves no trace.

The prompt callbacks (approval, sudo, vault) and the tool whitelist are thread-local. Both ways of
carrying them, ``propagate_context_to_thread`` and execute_code's ``CellAuthority``, must put back what
the running thread had, and a callback that cannot be carried must not take the whitelist with it:
no callback denies a prompt, no whitelist allows every tool. Regression for #160783.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.vault_backends import unlock as vault_unlock
from hermes_cli.plugins import clear_thread_tool_whitelist, get_pre_tool_call_directive, set_thread_tool_whitelist
from tools import context, terminal_tool
from tools.code_kernel import CellAuthority
from tools.context import propagate_context_to_thread


@pytest.fixture(autouse=True)
def _clean_thread():
    yield
    terminal_tool.set_approval_callback(None)
    vault_unlock.set_current_session_id(None)
    clear_thread_tool_whitelist()


def _propagated(probe):
    return propagate_context_to_thread(probe)


def _through_cell(probe, monkeypatch):
    monkeypatch.setattr("tools.calls.handle_function_call", lambda *a, **k: json.dumps(probe()))
    authority = CellAuthority("turn-1")
    return lambda: json.loads(authority.dispatch("web_search", {"query": "q"}))


@pytest.fixture(params=["propagate", "cell"])
def carry(request, monkeypatch):
    """``carry(probe)`` captures this thread's state now; the result runs *probe* under it."""
    if request.param == "propagate":
        return _propagated
    return lambda probe: _through_cell(probe, monkeypatch)


def _broken(*_args):
    raise RuntimeError("callback storage unavailable")


@pytest.mark.parametrize("accessor", ["_get_approval_callback", "set_approval_callback"])
def test_a_broken_prompt_callback_does_not_drop_the_whitelist(carry, monkeypatch, accessor):
    terminal_tool.set_approval_callback(lambda *a, **k: "deny")
    set_thread_tool_whitelist({"skill_manage"})
    with monkeypatch.context() as broken, ThreadPoolExecutor(max_workers=1) as pool:
        broken.setattr(terminal_tool, accessor, _broken)
        run = carry(lambda: get_pre_tool_call_directive("web_search", {})[0])
        assert pool.submit(run).result() == "block"


def test_a_call_whose_whitelist_cannot_be_installed_does_not_run(carry, monkeypatch):
    ran = []
    set_thread_tool_whitelist({"skill_manage"})
    run = carry(lambda: ran.append(1))
    monkeypatch.setattr(context, "_set_tool_whitelist", _broken)
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(RuntimeError, match="unavailable"):
        pool.submit(run).result()
    assert not ran


def test_a_whitelist_that_cannot_be_read_refuses_the_dispatch(carry, monkeypatch):
    monkeypatch.setattr(context, "_get_tool_whitelist", _broken)
    with pytest.raises(RuntimeError, match="unavailable"):
        carry(lambda: None)


def test_an_inline_run_leaves_the_capturing_threads_state_as_it_was(carry):
    def approve(*_args, **_kwargs):
        return "deny"

    terminal_tool.set_approval_callback(approve)
    vault_unlock.set_current_session_id("sess-A")
    set_thread_tool_whitelist({"skill_manage"})
    assert carry(lambda: terminal_tool._get_approval_callback() is approve)() is True
    assert terminal_tool._get_approval_callback() is approve
    assert vault_unlock.get_current_session_id() == "sess-A"
    assert get_pre_tool_call_directive("web_search", {})[0] == "block"


def test_inline_dispatch_restores_approval_callback_after_exception():
    callback = object()
    terminal_tool.set_approval_callback(callback)

    def raises():
        assert terminal_tool._get_approval_callback() is callback
        raise ValueError("probe")

    with pytest.raises(ValueError, match="probe"):
        propagate_context_to_thread(raises)()
    assert terminal_tool._get_approval_callback() is callback


def test_empty_parent_masks_reused_worker_callback_and_restores_it(carry):
    sentinel = object()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(terminal_tool.set_approval_callback, sentinel).result()
        run = carry(lambda: terminal_tool._get_approval_callback() is None)
        assert pool.submit(run).result() is True
        assert pool.submit(terminal_tool._get_approval_callback).result() is sentinel


def test_a_failed_install_leaves_no_earlier_callback_on_the_worker(carry, monkeypatch):
    """The approval callback is installed before the sudo one fails; it must not outlive the call."""
    terminal_tool.set_approval_callback(lambda *a, **k: "once")
    with ThreadPoolExecutor(max_workers=1) as pool:
        with monkeypatch.context() as broken:
            broken.setattr(terminal_tool, "set_sudo_password_callback", _broken)
            pool.submit(carry(lambda: None)).result()
        assert pool.submit(terminal_tool._get_approval_callback).result() is None
