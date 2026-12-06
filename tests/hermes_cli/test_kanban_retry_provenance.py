"""Bounded kanban retry provenance built by a ``-q`` worker (``_build_kanban_retry_provenance``).

The projection must come from the worker session's own main-loop usage rows, never from the configured route or
auxiliary usage, and must record a route it cannot know as unknown rather than guess.
"""

import hashlib
import json
from types import SimpleNamespace

from hermes_cli import cli_single_query as single_query
from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from persistence.sqlite.conversation.usage import _delta_kwargs
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder

_TOOLS = [{"type": "function", "function": {"name": "safe_tool", "parameters": {"type": "object"}}}]
_FALLBACK = UsageDelta(
    tokens=TokenCounts(input_tokens=10, output_tokens=1), api_call_count=1, source="cli",
    route=BillingRoute(model="fallback-model", billing_provider="fallback-provider"),
)


def _schema_sha256(tools) -> str:
    return hashlib.sha256(
        json.dumps(tools, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _worker(handle, session_id: str):
    """A ``-q`` worker whose agent owns its store and was configured for another route than it ran on."""
    return SimpleNamespace(
        session_id="originating-session", model="configured-primary",
        agent=SimpleNamespace(
            session_id=session_id, tools=_TOOLS, _session_db=handle, persistence=handle,
            model="configured-primary", provider="configured-provider",
        ),
    )


def _store(tmp_path, session_id: str):
    handle = open_persistence(profile_scope(home=tmp_path))
    handle.sessions.create(NewSession(session_id=SessionId(session_id), source="cli", model="configured-primary"))
    return handle


def test_projection_uses_worker_session_routes_and_never_the_configured_route(tmp_path):
    handle = _store(tmp_path, "worker-session-actual")
    try:
        handle.usage.queue_usage(SessionId("worker-session-actual"), _FALLBACK)
        handle.usage.record_auxiliary_usage(
            SessionId("worker-session-actual"), "vision", model="vision-model", billing_provider="vision-provider",
            tokens=TokenCounts(input_tokens=4),
        )
        assert handle.usage.flush_usage() is True
        provenance = single_query._build_kanban_retry_provenance(_worker(handle, "worker-session-actual"))
    finally:
        handle.close()

    assert provenance["worker_session_id"] == "worker-session-actual"
    assert provenance["actual_routes"] == [{"provider": "fallback-provider", "model": "fallback-model"}]
    for configured in ("configured-primary", "configured-provider", "vision-model", "vision-provider"):
        assert configured not in json.dumps(provenance)
    assert provenance["schema_sha256"] == _schema_sha256(_TOOLS)
    assert "schema_sha256" not in provenance["unknown_fields"]
    assert "source_generation_id" in provenance["unknown_fields"]


def test_projection_records_routes_unknown_without_an_actual_main_loop_row(tmp_path):
    handle = _store(tmp_path, "worker-session-empty")
    try:
        provenance = single_query._build_kanban_retry_provenance(_worker(handle, "worker-session-empty"))
    finally:
        handle.close()

    assert provenance["actual_routes"] == []
    assert "actual_routes" in provenance["unknown_fields"]
    assert "configured-primary" not in json.dumps(provenance)


def test_projection_records_routes_unknown_while_usage_is_still_queued(tmp_path):
    handle = _store(tmp_path, "worker-session-queued")
    holder = raw_holder(handle)
    try:
        with holder._token_queue_cond:  # queued with no writer started: it stays pending
            holder._token_queue.append((SessionId("worker-session-queued"), _delta_kwargs(_FALLBACK)))
        provenance = single_query._build_kanban_retry_provenance(_worker(handle, "worker-session-queued"))
        assert len(holder._token_queue) == 1, "building the projection drained the accounting queue"
    finally:
        handle.close()

    assert provenance["actual_routes"] is None
    assert "actual_routes" in provenance["unknown_fields"]
