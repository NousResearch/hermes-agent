"""Contract cases for the awaitable form: ``await store.aio.<repository>.<verb>(...)`` means exactly what the plain call means."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from persistence import AwaitableRepository, ExportTooLarge, StoreContention, TransientStoreError
from persistence.conversation.sessions import NewSession


def _awaited(awaitable):
    return asyncio.run(awaitable)


_REPOSITORIES = (
    "sessions", "messages", "lineage", "search", "usage", "maintenance", "state_meta", "profile_identity", "routing",
    "health", "admissions", "runtime", "bindings", "coordination", "worker_executions", "hosted_rooms",
    "hosted_room_peers", "hosted_room_replicas", "hosted_room_driver", "hosted_room_policy", "hosted_room_attachments",
    "usage_analytics",
)


# The verbs whose declared return is a context manager: entered on the loop thread, the block's reads would run on other threads.
_CONTEXT_VERBS = {("messages", "read_snapshot")}
# The verbs that stream rows lazily: awaited whole they would hold every row at once and could not stop early.
_STREAMED_VERBS = {
    ("messages", "terminal_tool_call_payloads"), ("messages", "blocked_tool_result_payloads"), ("messages", "spillover_reference_rows"),
    ("messages", "terminal_approval_results"),
}


def test_every_repository_has_its_awaitable_form(backend, scope_a):
    store = backend.open(scope_a)
    for name in _REPOSITORIES:
        repository = getattr(store, name)
        verbs = [v for v in dir(repository) if not v.startswith("_") and callable(getattr(repository, v)) and (name, v) not in _CONTEXT_VERBS | _STREAMED_VERBS]
        assert verbs and all(callable(getattr(getattr(store.aio, name), v)) for v in verbs)


def test_a_streamed_verb_has_no_awaitable_form(backend, scope_a):
    store = backend.open(scope_a)
    # CONTRACT: a verb that streams its rows is refused in the awaitable form, like a context-manager verb; event-loop code iterates the plain verb off the loop.
    for name, verb in _STREAMED_VERBS:
        with pytest.raises(AttributeError, match=f"{verb}.*plain"):
            getattr(getattr(store.aio, name), verb)
    assert list(store.messages.terminal_tool_call_payloads(since_ts=0.0)) == []


def test_a_verb_returning_a_context_manager_has_no_awaitable_form(backend, scope_a):
    store = backend.open(scope_a)
    for name, verb in _CONTEXT_VERBS:
        with pytest.raises(AttributeError, match=f"{verb}.*plain"):
            getattr(getattr(store.aio, name), verb)
    with store.messages.read_snapshot() as consistent:
        assert consistent() is True


def test_both_forms_give_identical_results(backend, scope_a):
    store_a = backend.open(scope_a)
    _awaited(store_a.aio.state_meta.set("aio:key", "one"))
    store_a.state_meta.set("aio:other", "two")
    assert _awaited(store_a.aio.state_meta.get("aio:other")) == store_a.state_meta.get("aio:other") == "two"
    assert store_a.state_meta.get("aio:key") == "one"
    assert _awaited(store_a.aio.state_meta.list_prefix("aio:")) == store_a.state_meta.list_prefix("aio:")
    _awaited(store_a.aio.sessions.create(NewSession(session_id="aio-s", source="cli")))
    assert _awaited(store_a.aio.sessions.get("aio-s")) == store_a.sessions.get("aio-s")
    assert _awaited(store_a.aio.health.probe()) == store_a.health.probe()


def test_both_forms_raise_the_same_error(backend, scope_a):
    store_a = backend.open(scope_a)
    with pytest.raises(ValueError) as plain:
        store_a.state_meta.get("")
    with pytest.raises(ValueError) as awaited:
        _awaited(store_a.aio.state_meta.get(""))
    assert type(awaited.value) is type(plain.value) and awaited.value.args == plain.value.args


class _Probe:
    """A stand-in repository recording where and with which context its verbs ran."""

    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker", default="unset")

    def where(self) -> tuple[int, str]:
        return threading.get_ident(), self.marker.get()

    def rows(self):
        yield from (1, 2, 3)

    def refuse(self) -> None:
        raise ExportTooLarge("s", 9, 3)

    def overloaded(self) -> None:
        raise StoreContention("write waited its whole patience")

    def _private(self) -> str:
        """A real private method: the awaitable view must refuse it by name, not because it is missing."""
        return "private"


def test_the_default_view_runs_off_the_loop_thread_with_the_callers_context():
    executor_store = ThreadPoolExecutor(max_workers=1)
    try:
        repository = AwaitableRepository(_Probe(), executor_store)

        async def scenario():
            _Probe.marker.set("caller")
            thread, marker = await repository.where()
            return threading.get_ident(), thread, marker, await repository.rows()

        loop_thread, verb_thread, marker, rows = asyncio.run(scenario())
        assert verb_thread != loop_thread and marker == "caller"
        assert rows == (1, 2, 3)
        with pytest.raises(ExportTooLarge) as refused:
            asyncio.run(repository.refuse())
        assert (refused.value.session_id, refused.value.message_count, refused.value.limit) == ("s", 9, 3)
        with pytest.raises(AttributeError):
            _ = repository._private
        assert _Probe()._private() == "private"
    finally:
        executor_store.shutdown(wait=True)


def test_call_runs_a_composite_on_the_stores_executor_with_the_callers_context(backend, scope_a):
    store = backend.open(scope_a)
    store.state_meta.set("aio:call", "one")

    def composite(key):
        return threading.get_ident(), _Probe.marker.get(), store.state_meta.get(key)

    async def scenario():
        _Probe.marker.set("caller")
        return threading.get_ident(), await store.aio.call(composite, "aio:call")

    loop_thread, (call_thread, marker, value) = asyncio.run(scenario())
    assert call_thread != loop_thread and marker == "caller" and value == "one"
    with pytest.raises(ValueError):
        asyncio.run(store.aio.call(store.state_meta.get, ""))


def test_overload_is_a_transient_store_error_with_reason_busy():
    executor_store = ThreadPoolExecutor(max_workers=1)
    try:
        with pytest.raises(TransientStoreError) as overloaded:
            asyncio.run(AwaitableRepository(_Probe(), executor_store).overloaded())
        assert overloaded.value.reason == "busy"
        assert TransientStoreError("disk i/o error").reason is None
    finally:
        executor_store.shutdown(wait=True)
