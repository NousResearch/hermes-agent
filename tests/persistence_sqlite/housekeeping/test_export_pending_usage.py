"""Bulk exports use the same best-effort accounting read as single-session exports."""

import asyncio
import json
import threading
import time

import pytest

from hermes_cli.session_export import render_sessions_export, to_legacy_export_dict
from persistence.conversation.usage import TokenCounts, UsageDelta
from persistence.core.answering import answering_client
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.mark.parametrize("include_compacted", [False, True])
@pytest.mark.parametrize("source", [None, "cli"])
def test_export_all_preserves_pending_usage_on_restore(backend, scope_a, scope_b, monkeypatch,
                                                       include_compacted, source):
    store = backend.open(scope_a)
    seed_session(store, "pending", "cli")
    seed_messages(store, "pending", {"role": "user", "content": "Preserve this conversation."})
    seed_session(store, "other", "telegram")
    delta = UsageDelta(
        tokens=TokenCounts(input_tokens=123, output_tokens=7, cache_read_tokens=11,
                           cache_write_tokens=13, reasoning_tokens=17),
        api_call_count=2, estimated_cost_usd=0.5, actual_cost_usd=0.25, source="cli",
    )

    # Leave a real delta pending for the reader to drain, independent of thread scheduling.
    holder = raw_holder(store)
    monkeypatch.setattr(holder, "_token_writer_loop", lambda: None)
    store.usage.queue_usage("pending", delta)
    writer = holder._token_writer_thread
    writer.join(timeout=5)
    assert not writer.is_alive()

    exports = store.maintenance.export_all(source=source, include_compacted=include_compacted,
                                           include_inactive=not include_compacted)
    expected_ids = {"pending", "other"} if source is None else {"pending"}
    assert {row.session.id for row in exports} == expected_ids
    text = render_sessions_export([to_legacy_export_dict(row) for row in exports])
    restored = backend.open(scope_b)
    result = restored.maintenance.import_sessions([json.loads(line) for line in text.splitlines()])
    assert result.ok and result.imported == len(expected_ids)
    saved = restored.maintenance.export_session("pending")
    assert [message.content for message in saved.messages] == ["Preserve this conversation."]
    assert saved.session.input_tokens == 123
    assert saved.session.output_tokens == 7
    assert saved.session.cache_read_tokens == 11
    assert saved.session.cache_write_tokens == 13
    assert saved.session.reasoning_tokens == 17
    assert saved.session.api_call_count == 2
    assert saved.session.estimated_cost_usd == 0.5
    assert saved.session.actual_cost_usd == 0.25


@pytest.mark.parametrize("on_loop", [False, True])
def test_export_all_does_not_wait_for_a_busy_writer(backend, scope_a, monkeypatch, on_loop):
    store = backend.open(scope_a)
    seed_session(store, "pending", "cli")
    holder = raw_holder(store)
    release = threading.Event()
    run_writer = holder._token_writer_loop

    def paused_writer():
        release.wait(timeout=10)
        run_writer()

    async def export_on_loop():
        return store.maintenance.export_all()

    monkeypatch.setattr(holder, "_token_writer_loop", paused_writer)
    store.usage.queue_usage("pending", UsageDelta(tokens=TokenCounts(input_tokens=123)))
    try:
        started = time.monotonic()
        if on_loop:
            rows = asyncio.run(export_on_loop())
        else:
            with answering_client():
                rows = store.maintenance.export_all()
        assert time.monotonic() - started < 2
        assert rows[0].session.input_tokens == 0
    finally:
        release.set()
    assert store.usage.flush_usage()
    assert store.maintenance.export_all()[0].session.input_tokens == 123
