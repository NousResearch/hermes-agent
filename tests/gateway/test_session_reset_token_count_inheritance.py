"""A compression-exhaustion auto-reset must not hand the successor session the exhausted
session's provider token count — and a legitimate compression CHILD's reading must survive.

The reset rotates the route to a NEW session mid-turn, but ``agent_result`` still carries the
provider reading that belongs to the OLD transcript. Stamping that reading onto the new entry
gives the fresh session a token count it never had: gateway hygiene then reads it as "actual"
usage, sees it above threshold, and auto-compresses that fresh session on every turn until the
count is cleared.

The persistence step therefore attributes the reading to the runner's EFFECTIVE session id
(``agent_result["session_id"]`` — a successful compression split adopts a child whose reading is
valid) and relies on the store's ``expected_session_id`` compare-and-swap: the write only lands
while the route still names the reading's owner. These tests use a store double that implements
the same guard so the owner-vs-successor distinction is exercised, not assumed.
"""
from types import SimpleNamespace

import pytest

from gateway.run_turn_persistence import GatewayTurnPersistenceMixin
from gateway.session import SessionEntry

LAUNCH_ID = "20260101_000000_aaaaaaaa"
SUCCESSOR_ID = "20260101_000001_bbbbbbbb"
CHILD_ID = "20260101_000002_child01"


class _GuardedStore:
    """Minimal async_session_store double with the real ``expected_session_id`` CAS semantics
    (gateway/session.py update_session): the write lands only while ``routes[key]`` still names
    the expected session, and is dropped otherwise."""

    def __init__(self):
        self.routes = {}
        self.written = []  # (session_key, last_prompt_tokens) that LANDED
        self.skipped = []  # (session_key, expected_session_id) that were dropped
        self.rows = []

    async def update_session(self, session_key, last_prompt_tokens=None, touch_activity=True,
                             expected_session_id=None):
        if expected_session_id is not None and self.routes.get(session_key) != expected_session_id:
            self.skipped.append((session_key, expected_session_id))
            return
        self.written.append((session_key, last_prompt_tokens))

    async def _save(self):
        return None

    async def append_to_transcript(self, sid, row, skip_db=False):
        self.rows.append((sid, row.get("role")))


def _runner_with_store():
    """Bind the real ``_hmwa_persist_turn_transcript`` to a bare object.

    ``GatewayRunner.__init__`` touches the real Hermes home, so bind the method onto a plain
    namespace instead: the method under test only needs ``self.async_session_store``.
    """
    async def _refresh(*_a, **_k):
        return None

    runner = SimpleNamespace(async_session_store=_GuardedStore(), _session_db=None,
                             _refresh_agent_cache_message_count=_refresh)
    runner._hmwa_persist_turn_transcript = (
        GatewayTurnPersistenceMixin._hmwa_persist_turn_transcript.__get__(runner)
    )
    runner._hmwa_user_transcript_entry = GatewayTurnPersistenceMixin._hmwa_user_transcript_entry
    return runner


def _entry(session_key: str, session_id: str) -> SessionEntry:
    return SessionEntry(
        session_key=session_key,
        session_id=session_id,
        created_at=SimpleNamespace(isoformat=lambda: "2026-01-01T00:00:00"),
        updated_at=SimpleNamespace(isoformat=lambda: "2026-01-01T00:00:00"),
    )


def _prepared():
    return SimpleNamespace(history=[], message_text="", persistence_owner=None,
                           persist_user_display_kind=None, persist_user_message=False,
                           persist_user_timestamp=None)


@pytest.mark.asyncio
async def test_reset_successor_keeps_its_zero_reading():
    """The route rotated to a fresh successor (real reset already ran): the old reading must be
    dropped by the store's expected_session_id guard, leaving the successor's default of zero."""
    runner = _runner_with_store()
    key = "agent:main:discord:dm:1"
    runner.async_session_store.routes[key] = SUCCESSOR_ID
    successor = _entry(key, SUCCESSOR_ID)

    agent_result = {"last_prompt_tokens": 907_317, "session_id": LAUNCH_ID}

    await runner._hmwa_persist_turn_transcript(
        event=SimpleNamespace(internal=False, message_id="m1"),
        source=SimpleNamespace(platform=None),
        session_entry=successor,
        session_key=key,
        agent_result=agent_result,
        agent_messages=[],
        prepared=_prepared(),
        response="",
        agent_failed_early=False,
        hidden_reasoning_incomplete=False,
        is_context_overflow_failure=False,
        usage_session_id=LAUNCH_ID,
    )

    assert runner.async_session_store.written == [], (
        "the exhausted session's reading must not be written over the successor route"
    )
    assert runner.async_session_store.skipped == [(key, LAUNCH_ID)]
    assert successor.last_prompt_tokens == 0, (
        "the successor must keep the fresh-entry default: gateway hygiene would read a real "
        "count as usage and re-compress every turn"
    )


@pytest.mark.asyncio
async def test_compression_child_reading_survives_on_its_adopted_route():
    """A SUCCESSFUL compression split adopted a child session mid-run: the runner's effective
    id is the child and the route already names it. That reading is legitimate — it must land."""
    runner = _runner_with_store()
    key = "agent:main:discord:dm:2"
    runner.async_session_store.routes[key] = CHILD_ID  # adopt_compression_child already ran
    child_entry = _entry(key, CHILD_ID)

    agent_result = {"last_prompt_tokens": 42_000, "session_id": CHILD_ID}

    await runner._hmwa_persist_turn_transcript(
        event=SimpleNamespace(internal=False, message_id="m2"),
        source=SimpleNamespace(platform=None),
        session_entry=child_entry,
        session_key=key,
        agent_result=agent_result,
        agent_messages=[],
        prepared=_prepared(),
        response="",
        agent_failed_early=False,
        hidden_reasoning_incomplete=False,
        is_context_overflow_failure=False,
        usage_session_id=CHILD_ID,  # != the launch id: the naive launch-vs-route
        # mismatch check would have zeroed this legitimate child reading
    )

    _key, value = runner.async_session_store.written[-1]
    assert value == 42_000, "a legitimate compression child's reading must not be dropped"


@pytest.mark.asyncio
async def test_same_session_turn_still_persists_its_own_token_count():
    """The guard must not suppress the normal case: a turn that ran under the routed session
    keeps writing its own provider reading."""
    runner = _runner_with_store()
    key = "agent:main:discord:dm:3"
    runner.async_session_store.routes[key] = LAUNCH_ID
    entry = _entry(key, LAUNCH_ID)

    await runner._hmwa_persist_turn_transcript(
        event=SimpleNamespace(internal=False, message_id="m3"),
        source=SimpleNamespace(platform=None),
        session_entry=entry,
        session_key=key,
        agent_result={"last_prompt_tokens": 42_000},
        agent_messages=[],
        prepared=_prepared(),
        response="",
        agent_failed_early=False,
        hidden_reasoning_incomplete=False,
        is_context_overflow_failure=False,
        usage_session_id=LAUNCH_ID,
    )

    _key, value = runner.async_session_store.written[-1]
    assert value == 42_000
