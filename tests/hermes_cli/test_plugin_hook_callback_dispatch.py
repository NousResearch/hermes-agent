"""``PluginManager.ainvoke_hook_callback`` and ``plugins.ahas_hook``, for callers on an event loop that
must not wait on a plugin: one callback of a fail-open hook answered or failed on its own, dispatched as
``invoke_hook`` dispatches it, and whether a hook has a callback, without a thread while this home's
plugins are loaded.
"""

import asyncio
import logging
import threading

import pytest

from hermes_cli import plugins
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tests.waiting import async_wait_until

HOOK = "access_group_fields"  # a bounded hook


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))
    mgr = PluginManager()
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: mgr)
    return mgr


def _ask(manager, callback, hook=HOOK, **kwargs):
    async def scenario():
        return await manager.ainvoke_hook_callback(hook, callback, **kwargs)
    return asyncio.run(scenario())


def test_each_callback_is_answered_or_failed_on_its_own(manager, caplog):
    def narrow(scope_id):  # a narrow signature gets only what it names
        return {"prompt": scope_id}

    async def narrow_async(session_key):
        return session_key

    def raises(**kw):
        raise RuntimeError("plain plugin broke")

    async def raises_async(**kw):
        raise RuntimeError("async plugin broke")

    assert _ask(manager, narrow, scope_id="1", session_key="s") == (True, {"prompt": "1"})
    assert _ask(manager, narrow_async, scope_id="1", session_key="s") == (True, "s")
    assert _ask(manager, lambda **kw: None, scope_id="1") == (True, None)
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        assert _ask(manager, raises, scope_id="1") == (False, None)
        assert _ask(manager, raises_async, scope_id="1") == (False, None)
    assert "plain plugin broke" in caplog.text and "async plugin broke" in caplog.text


def test_a_plain_callback_leaves_the_loop_free(manager, monkeypatch):
    """The callback waits for the loop: run anywhere that holds the loop, it would wait in vain."""
    monkeypatch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 5.0)
    started, loop_ran = threading.Event(), threading.Event()

    def waits_for_the_loop(**kw):
        started.set()
        return loop_ran.wait(4)

    async def scenario():
        asking = asyncio.ensure_future(manager.ainvoke_hook_callback(HOOK, waits_for_the_loop, session_key="s"))
        await async_wait_until(started.is_set, timeout=5, what="the callback started")
        loop_ran.set()
        return await asking

    assert asyncio.run(scenario()) == (True, True)


def test_a_callback_that_timed_out_is_skipped_for_its_back_off(manager, monkeypatch):
    """Async or plain: the next call, from another session, does not reach it."""
    monkeypatch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 0.2)
    release, calls = threading.Event(), []

    async def hangs(**kw):
        calls.append(("hangs", kw["session_key"]))
        await asyncio.Event().wait()

    def blocks(**kw):
        calls.append(("blocks", kw["session_key"]))
        release.wait(10)

    try:
        for callback in (hangs, blocks):
            assert _ask(manager, callback, session_key="s-1") == (False, None)
            assert _ask(manager, callback, session_key="s-2") == (False, None)
    finally:
        release.set()
    assert calls == [("hangs", "s-1"), ("blocks", "s-1")]


def test_an_unbounded_hook_is_awaited_whole_and_not_backed_off(manager, monkeypatch):
    monkeypatch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 0.05)
    calls = []

    async def slow(**kw):
        calls.append(kw)
        await asyncio.sleep(0.2)  # health: allow HX013 -- outlasting the hook timeout is the behaviour under test
        if len(calls) == 1:
            raise TimeoutError("its own")  # a failure of the callback, not the hook timeout
        return "done"

    assert _ask(manager, slow, hook="pre_gateway_dispatch", event="e") == (False, None)
    assert _ask(manager, slow, hook="pre_gateway_dispatch", event="e") == (True, "done")


@pytest.mark.parametrize("hook", ["pre_tool_call", "subagent_stop"])
def test_a_hook_that_fails_closed_or_keeps_its_thread_is_refused(manager, hook):
    with pytest.raises(ValueError):
        _ask(manager, lambda **kw: None, hook=hook)


@pytest.mark.parametrize("plain", [False, True], ids=["async", "plain"])
def test_only_a_cancellation_of_the_awaiting_task_passes(manager, plain):
    started, release = threading.Event(), threading.Event()

    async def cancels(**kw):
        raise asyncio.CancelledError()

    async def never(**kw):
        started.set()
        await asyncio.Event().wait()

    def blocks(**kw):
        started.set()
        release.wait(10)

    async def scenario():
        assert await manager.ainvoke_hook_callback(HOOK, cancels, session_key="s") == (False, None)
        task = asyncio.ensure_future(manager.ainvoke_hook_callback(HOOK, blocks if plain else never, session_key="s"))
        await async_wait_until(started.is_set, timeout=5, what="the callback started")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    try:
        asyncio.run(scenario())
    finally:
        release.set()


def test_ahas_hook_asks_off_the_loop_until_the_registry_is_loaded(manager, monkeypatch):
    threads = []
    monkeypatch.setattr(plugins, "has_hook", lambda name: threads.append(threading.get_ident()) or name == HOOK)

    async def ask():
        return await plugins.ahas_hook(HOOK), threading.get_ident()

    found, loop_thread = asyncio.run(ask())
    assert found is True and len(threads) == 1 and threads[0] != loop_thread
    manager._discovered = True
    PluginContext(PluginManifest(name="kb", key="kb", source="user"), manager).register_hook(HOOK, lambda **kw: None)
    threads.clear()
    assert asyncio.run(ask())[0] is True and threads == []
