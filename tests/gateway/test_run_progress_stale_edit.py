"""Progress coalescing recovers when its editable message disappeared (#9136).

A progress edit that fails because the anchor message is gone used to disable editing for the
rest of the turn and drop the lines already coalesced into it. Only verified stale/deleted-message
failures re-anchor the complete history on a fresh bubble; every other failure stays send-only
and bounded, and flood/transient outcomes keep their pending state instead of replaying history.

Drives the real ``GatewayTurnProgressMixin``; only the platform transport is a fake.
"""

import queue
import time
from collections import deque
from types import SimpleNamespace

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.run_turn_progress import GatewayTurnProgressMixin


class StaleProgressAdapter(BasePlatformAdapter):
    """Records sends/edits; queued outcomes simulate platform refusals and delivery shapes."""

    MAX_MESSAGE_LENGTH = 4000

    def __init__(self, *, edit_outcomes=(), send_outcomes=(), resume_outcomes=()):
        super().__init__(PlatformConfig(enabled=True, token="***"), Platform.DISCORD)
        self.sent, self.edits, self.resumed = [], [], []
        self.oversized_sends, self.oversized_edits = [], []
        self._edit_outcomes = deque(edit_outcomes)
        self._send_outcomes = deque(send_outcomes)
        self._resume_outcomes = deque(resume_outcomes)
        self._next_id = 100

    def _pop(self, outcomes, default):
        if not outcomes:
            return default()
        outcome = outcomes.popleft()
        return outcome() if callable(outcome) else outcome

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.sent.append(content)
        if len(content) > self.MAX_MESSAGE_LENGTH:
            self.oversized_sends.append(content)
        return self._pop(self._send_outcomes, self._ok_send)

    def _ok_send(self) -> SendResult:
        self._next_id += 1
        return SendResult(success=True, message_id=f"p{self._next_id}")

    async def edit_message(self, chat_id, message_id, content) -> SendResult:
        self.edits.append((message_id, content))
        if len(content) > self.MAX_MESSAGE_LENGTH:
            self.oversized_edits.append(content)
        return self._pop(
            self._edit_outcomes,
            lambda: SendResult(success=True, message_id=message_id),
        )

    async def _resume_partial_send(self, chat_id, result, *, reply_to=None, metadata=None):
        self.resumed.append(result)
        return self._pop(self._resume_outcomes, self._ok_send)

    async def send_typing(self, chat_id, metadata=None) -> None:
        return None

    async def stop_typing(self, chat_id) -> None:
        return None

    async def get_chat_info(self, chat_id: str):
        return {"id": chat_id}


def _small_adapter(**kwargs):
    adapter = StaleProgressAdapter(**kwargs)
    adapter.MAX_MESSAGE_LENGTH = 120
    return adapter


def _mixin(adapter, *, grouping="edit"):
    loop = GatewayTurnProgressMixin()
    loop._ctx = SimpleNamespace(
        source=SimpleNamespace(chat_id="c", platform=Platform.DISCORD, thread_id=None),
        _progress_metadata={},
        _progress_reply_to=None,
        _cleanup_progress=False,
        _cleanup_msg_ids=[],
        _run_still_current=lambda: True,
        progress_grouping=grouping,
        progress_mode="all",
        event_message_id=None,
        stream_consumer_holder=[None],
        last_was_terminal_block=[False],
        agent_holder=[SimpleNamespace(is_interrupted=False)],
        progress_queue=queue.Queue(),
        last_progress_msg=[None],
        repeat_count=[0],
        _native_slack_task_cards=False,
        _skip_discord_voice_consult_text_progress=lambda: False,
    )
    loop._runner = SimpleNamespace(_delivery_adapter_for=lambda source: adapter)
    return loop, loop._progress_edit_state(adapter)


def _coalesced(loop, st, *lines):
    for line in lines:
        loop._progress_absorb(st, line)
    return lines[-1]


def _stale_edit() -> SendResult:
    return SendResult(success=False, error="Bad Request: message to edit not found")


@pytest.mark.asyncio
async def test_stale_edit_replaces_anchor_with_full_history_and_keeps_editing():
    adapter = StaleProgressAdapter(edit_outcomes=[_stale_edit()])
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    msg = _coalesced(loop, st, "tool one", "tool two")

    await loop._progress_send_or_edit(st, msg)

    assert adapter.sent == ["tool one\ntool two"]
    assert st.can_edit and st.progress_msg_id == "p101"
    assert st.progress_lines == ["tool one", "tool two"]

    msg = _coalesced(loop, st, "tool three")
    await loop._progress_send_or_edit(st, msg)

    assert adapter.edits[-1] == ("p101", "tool one\ntool two\ntool three")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    ["Bad Request: chat not found", "Forbidden: bot was blocked by the user", "message is gone"],
)
async def test_non_stale_edit_failure_stays_send_only(error):
    adapter = StaleProgressAdapter(
        edit_outcomes=[SendResult(success=False, error=error)]
    )
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    msg = _coalesced(loop, st, "tool one", "tool two")

    await loop._progress_send_or_edit(st, msg)

    assert not st.can_edit
    assert adapter.sent == ["tool two"]


@pytest.mark.asyncio
async def test_timed_out_replacement_is_settled_without_replaying_history():
    adapter = StaleProgressAdapter(
        edit_outcomes=[_stale_edit()],
        send_outcomes=[SendResult(success=False, error="Request timed out")],
    )
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    msg = _coalesced(loop, st, "tool one", "tool two")

    await loop._progress_send_or_edit(st, msg)
    for _ in range(3):
        await loop._deliver_flood_pending_progress(st)

    assert adapter.sent == ["tool one\ntool two"]
    assert not st.can_edit
    assert st.progress_lines == []


@pytest.mark.asyncio
async def test_flood_refused_replacement_waits_and_then_reanchors():
    adapter = StaleProgressAdapter(
        edit_outcomes=[_stale_edit()],
        send_outcomes=[
            SendResult(success=False, error="flood_control:30", retry_after=30.0)
        ],
    )
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    msg = _coalesced(loop, st, "tool one", "tool two")

    await loop._progress_send_or_edit(st, msg)
    for _ in range(2):
        await loop._deliver_flood_pending_progress(st)

    assert adapter.sent == ["tool one\ntool two"]
    assert st.flood_until > 0 and st.progress_lines == ["tool one", "tool two"]
    assert st.progress_msg_id is None

    st.flood_until = 0.0
    await loop._deliver_flood_pending_progress(st)

    assert adapter.sent == ["tool one\ntool two", "tool one\ntool two"]
    assert st.can_edit and st.progress_msg_id == "p101"
    assert st.progress_lines == ["tool one", "tool two"]


@pytest.mark.asyncio
async def test_partial_replacement_resumes_only_the_undelivered_tail():
    partial = SendResult(
        success=False,
        error="split delivery interrupted",
        raw_response={"partial_overflow": True, "undelivered_chunks": ["tail"]},
    )
    adapter = StaleProgressAdapter(edit_outcomes=[_stale_edit()], send_outcomes=[partial])
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    msg = _coalesced(loop, st, "tool one", "tool two")

    await loop._progress_send_or_edit(st, msg)
    assert adapter.sent == ["tool one\ntool two"]
    assert not st.can_edit

    await loop._owed_tail_blocks(st)

    assert len(adapter.sent) == 1  # the visible head is never replayed
    assert len(adapter.resumed) == 1
    assert st.owed_tail is None


@pytest.mark.asyncio
async def test_idless_replacement_switches_to_bounded_send_only():
    adapter = _small_adapter(
        edit_outcomes=[_stale_edit()],
        send_outcomes=[SendResult(success=True, message_id=None)],
    )
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    msg = _coalesced(loop, st, "tool one", "tool two")

    await loop._progress_send_or_edit(st, msg)
    assert adapter.sent == ["tool one\ntool two"]
    assert not st.can_edit

    oversized = "MARK " + "x" * 180
    await loop._progress_send_or_edit(st, oversized)

    assert adapter.oversized_sends == []
    assert adapter.sent[1:] and all(len(text) <= 120 for text in adapter.sent[1:])
    assert "".join(adapter.sent[1:]).replace("\n", "").replace(" ", "") == oversized.replace(" ", "")


@pytest.mark.asyncio
async def test_permanent_edit_failure_routes_later_oversized_item_bounded():
    adapter = _small_adapter(
        edit_outcomes=[SendResult(success=False, error="Forbidden: bot was blocked by the user")]
    )
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    msg = _coalesced(loop, st, "tool one", "tool two")
    await loop._progress_send_or_edit(st, msg)
    assert not st.can_edit

    oversized = "MARK " + "y" * 180
    await loop._progress_send_or_edit(st, oversized)

    assert adapter.oversized_sends == []
    assert adapter.sent[1:] and all(len(text) <= 120 for text in adapter.sent[1:])
    assert "".join(adapter.sent[1:]).replace("\n", "").replace(" ", "") == oversized.replace(" ", "")


@pytest.mark.asyncio
async def test_stale_overflow_roll_replaces_first_group_and_keeps_newest_anchor():
    adapter = _small_adapter(edit_outcomes=[_stale_edit()])
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    for i in range(6):
        loop._progress_absorb(st, f"step {i} " + "z" * 30)

    assert await loop._roll_progress_overflow_if_needed(st)

    assert adapter.edits[0][0] == "7"
    assert len(adapter.sent) >= 2 and all(len(text) <= 120 for text in adapter.sent)
    assert st.can_edit and st.progress_msg_id == f"p{100 + len(adapter.sent)}"
    assert st.progress_lines == adapter.sent[-1].split("\n")
    shown = "\n".join(adapter.sent)
    assert all(f"step {i}" in shown for i in range(6))


@pytest.mark.asyncio
async def test_retryable_overflow_edit_keeps_pending_state_without_fallback():
    adapter = _small_adapter(
        edit_outcomes=[
            SendResult(success=False, error="temporary network failure", retryable=True)
        ]
    )
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    for i in range(6):
        loop._progress_absorb(st, f"step {i} " + "z" * 30)
    pending = list(st.progress_lines)

    assert await loop._roll_progress_overflow_if_needed(st)

    assert adapter.sent == []
    assert st.can_edit and st.progress_msg_id == "7"
    assert st.progress_lines == pending

    assert await loop._roll_progress_overflow_if_needed(st)
    assert adapter.sent and st.progress_msg_id == f"p{100 + len(adapter.sent)}"


@pytest.mark.asyncio
async def test_final_flush_recovers_deleted_anchor_with_full_history():
    adapter = StaleProgressAdapter(edit_outcomes=[_stale_edit()])
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    _coalesced(loop, st, "tool one", "tool two")

    await loop._flush_progress_edit(st)

    assert adapter.sent == ["tool one\ntool two"]
    assert st.can_edit and st.progress_msg_id == "p101"


@pytest.mark.asyncio
async def test_final_flush_retryable_edit_does_not_fall_back():
    adapter = StaleProgressAdapter(
        edit_outcomes=[
            SendResult(success=False, error="temporary network failure", retryable=True)
        ]
    )
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    _coalesced(loop, st, "tool one", "tool two")

    await loop._flush_progress_edit(st)

    assert adapter.sent == []
    assert st.can_edit and st.progress_msg_id == "7"
    assert st.progress_lines == ["tool one", "tool two"]


@pytest.mark.asyncio
async def test_final_flush_inside_flood_window_sends_nothing():
    adapter = StaleProgressAdapter()
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    _coalesced(loop, st, "tool one", "tool two")
    st.flood_until = time.monotonic() + 60

    await loop._flush_progress_edit(st)

    assert adapter.edits == [] and adapter.sent == []
    assert st.can_edit and st.progress_msg_id == "7"


@pytest.mark.asyncio
async def test_final_flush_permanent_failure_sends_buffered_history_bounded():
    adapter = _small_adapter(
        edit_outcomes=[SendResult(success=False, error="Forbidden: not enough rights")]
    )
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    _coalesced(loop, st, "tool one " + "a" * 80, "tool two " + "b" * 80)

    await loop._flush_progress_edit(st)

    assert adapter.oversized_sends == []
    assert adapter.sent and all(len(text) <= 120 for text in adapter.sent)
    assert "tool one" in adapter.sent[0] and "tool two" in "".join(adapter.sent)
    assert not st.can_edit


@pytest.mark.asyncio
async def test_content_reset_after_recovered_anchor_starts_a_fresh_bubble():
    adapter = StaleProgressAdapter(edit_outcomes=[_stale_edit()])
    loop, st = _mixin(adapter)
    st.progress_msg_id, st.can_edit = "7", True
    msg = _coalesced(loop, st, "tool one", "tool two")
    await loop._progress_send_or_edit(st, msg)
    assert st.progress_msg_id == "p101"

    loop._reset_progress_bubble(st)
    msg = _coalesced(loop, st, "tool three")
    await loop._progress_send_or_edit(st, msg)

    assert adapter.sent[-1] == "tool three"
    assert st.progress_msg_id == "p102"
